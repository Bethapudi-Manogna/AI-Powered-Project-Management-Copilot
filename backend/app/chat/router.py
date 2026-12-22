"""Integrated Copilot chatbot combining dashboard, PDFs, ML risk, SHAP, and Gemini."""

from datetime import date, datetime
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, Query
from google import genai
from pydantic import BaseModel, Field

from app.auth.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.utils import compute_task_rollup, get_owned_project, utc_now, utc_today
from app.ml.schemas import RecommendationItem
from app.ml.service import EffortOverrunPredictor, get_predictor, summarize_project_risk
from app.rag.qa_service import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODEL_CANDIDATES,
    generate_grounded_answer,
)
from app.rag.retriever import retrieve_chunks
from app.rag.schemas import CitationItem, RetrievalMode
from app.rag.vector_store import VectorStoreManager, get_vector_store
from app.xai.recommendations import generate_project_recommendations

router = APIRouter(prefix="/chat", tags=["copilot-chat"])


class ShapHighlight(BaseModel):
    task_title: str
    effort_overrun_probability: float
    risk_level: str
    top_drivers: list[str]


class ChatAskRequest(BaseModel):
    message: str = Field(min_length=2, max_length=2000)
    project_id: str | None = None
    retrieval_mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=12)
    session_id: str | None = None


class ChatAskResponse(BaseModel):
    session_id: str
    message: str
    answer: str
    answer_mode: str
    gemini_configured: bool
    project_id: str | None = None
    citations: list[CitationItem]
    dashboard_snapshot: dict[str, Any]
    ml_snapshot: dict[str, Any] | None = None
    shap_highlights: list[ShapHighlight] = []
    recommendations: list[RecommendationItem] = []
    created_at: datetime


class ChatHistoryItem(BaseModel):
    id: str
    session_id: str
    project_id: str | None = None
    message: str
    answer: str
    answer_mode: str
    citations: list[CitationItem]
    shap_highlights: list[ShapHighlight] = []
    recommendations: list[RecommendationItem] = []
    created_at: datetime


@router.get("/gemini-status")
async def get_gemini_status(
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Report whether GEMINI_API_KEY is configured without leaking any credentials."""
    _ = current_user
    return {
        "configured": settings.is_gemini_configured(),
        "model": DEFAULT_GEMINI_MODEL,
        "fallback_mode": "extractive_evidence",
    }


@router.post("/verify-gemini")
async def verify_gemini_connection(
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Test live Gemini API connectivity when GEMINI_API_KEY is configured."""
    _ = current_user
    if not settings.is_gemini_configured():
        return {
            "configured": False,
            "verified": False,
            "model": DEFAULT_GEMINI_MODEL,
            "detail": "GEMINI_API_KEY is not configured in .env; extractive fallback remains active.",
        }
    try:
        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        last_exc_name = "UnknownError"
        for model_name in GEMINI_MODEL_CANDIDATES:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents="Reply with OK.",
                )
                if (resp.text or "").strip():
                    return {
                        "configured": True,
                        "verified": True,
                        "model": model_name,
                        "detail": f"Live Gemini API call succeeded ({model_name}).",
                    }
            except Exception as exc:  # pragma: no cover - external network dependent
                last_exc_name = exc.__class__.__name__
        return {
            "configured": True,
            "verified": False,
            "model": DEFAULT_GEMINI_MODEL,
            "detail": f"Gemini verification failed across candidates ({last_exc_name}).",
        }
    except Exception as exc:  # pragma: no cover - external network dependent
        return {
            "configured": True,
            "verified": False,
            "model": DEFAULT_GEMINI_MODEL,
            "detail": f"Gemini verification failed ({exc.__class__.__name__}).",
        }


@router.post("/ask", response_model=ChatAskResponse)
async def chat_with_copilot(
    payload: ChatAskRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Any = Depends(get_db),
    vector_store: VectorStoreManager = Depends(get_vector_store),
    predictor: EffortOverrunPredictor = Depends(get_predictor),
) -> ChatAskResponse:
    """Answer a query grounded in dashboard KPIs, ML/SHAP risk, recommendations, and PDFs."""
    owner_id = current_user["id"]
    session_id = payload.session_id or uuid4().hex[:12]
    today = utc_today()

    if payload.project_id:
        project = await get_owned_project(db, payload.project_id, owner_id)
        projects_scope = [project]
        tasks = await db["tasks"].find({"owner_id": owner_id, "project_id": payload.project_id}).to_list(None)
    else:
        projects_scope = await db["projects"].find({"owner_id": owner_id}).to_list(None)
        tasks = await db["tasks"].find({"owner_id": owner_id}).to_list(None)

    project_names = {str(p["_id"]): p["name"] for p in projects_scope}
    tasks_by_proj: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        tasks_by_proj.setdefault(t["project_id"], []).append(t)

    rollup = compute_task_rollup(tasks, today)
    overdue_titles = [
        t["title"]
        for t in tasks
        if t.get("status") != "completed" and date.fromisoformat(t["deadline"]) < today
    ]
    total_tasks = rollup["task_count"]
    completed = rollup["completed_tasks"]
    open_tasks_count = total_tasks - completed
    blocked = rollup["blocked_tasks"]
    avg_progress = rollup["avg_progress"]

    dashboard_snapshot = {
        "project_count": len(projects_scope),
        "total_tasks": total_tasks,
        "open_tasks": open_tasks_count,
        "completed_tasks": completed,
        "blocked_tasks": blocked,
        "overdue_tasks": len(overdue_titles),
        "avg_progress": avg_progress,
    }
    dashboard_ctx = (
        f"Live Workspace Scope: {len(projects_scope)} project(s), {open_tasks_count} open task(s), "
        f"{completed} completed task(s) ({total_tasks} total), {blocked} blocked, "
        f"{len(overdue_titles)} overdue (average progress {avg_progress}%)."
    )
    if overdue_titles:
        dashboard_ctx += f" Overdue tasks: {', '.join(overdue_titles[:5])}."

    # Compute ML predictions + SHAP highlights across scoped tasks
    all_preds = [
        predictor.predict_task(
            t,
            project_names.get(t["project_id"], ""),
            project_tasks=tasks_by_proj.get(t["project_id"], []),
            today=today,
        )
        for t in tasks
    ]
    risk_summary = summarize_project_risk(all_preds)
    open_preds = sorted(
        risk_summary["open_preds"],
        key=lambda x: x.effort_overrun_probability,
        reverse=True,
    )

    ml_snapshot: dict[str, Any] | None = None
    ml_ctx = ""
    shap_highlights: list[ShapHighlight] = []
    recommendations: list[RecommendationItem] = []

    if all_preds:
        proj_score = risk_summary["project_risk_score"]
        proj_level = risk_summary["project_risk_level"]
        high_c = risk_summary["high_risk_tasks"]
        crit_c = risk_summary["critical_risk_tasks"]
        ml_snapshot = {
            "project_risk_level": proj_level,
            "project_risk_score": proj_score,
            "high_risk_tasks": high_c,
            "critical_risk_tasks": crit_c,
            "model_name": f"{predictor.model_name} (v2)",
        }
        ml_ctx = (
            f"Active Effort-Overrun Risk across open tasks: {proj_level} "
            f"(composite score {proj_score*100:.1f}%; advisory planning indicator distinct "
            f"from calendar overdue deadlines). {crit_c} Critical and {high_c} High risk open task(s)."
        )

        for p in open_preds[:3]:
            top_drivers = [
                f"{c.label} ({'+' if c.shap_value >= 0 else ''}{c.shap_value:.3f})"
                for c in p.shap_contributions[:3]
            ]
            shap_highlights.append(
                ShapHighlight(
                    task_title=p.title,
                    effort_overrun_probability=p.effort_overrun_probability,
                    risk_level=p.risk_level,
                    top_drivers=top_drivers,
                )
            )
        recommendations = generate_project_recommendations(
            task_predictions=all_preds,
            project_risk_level=proj_level,
            overdue_tasks=len(overdue_titles),
        )[:4]

    shap_ctx = "; ".join(
        f"{h.task_title} ({h.effort_overrun_probability*100:.1f}% {h.risk_level}): {', '.join(h.top_drivers)}"
        for h in shap_highlights
    )
    recs_ctx = "; ".join(f"[{r.category}] {r.title} - {r.action}" for r in recommendations)

    history_query: dict[str, Any] = {"owner_id": owner_id}
    if payload.project_id:
        history_query["project_id"] = payload.project_id
    if payload.session_id:
        history_query["session_id"] = payload.session_id
    prior_turns = (
        await db["chat_messages"].find(history_query).sort("created_at", -1).to_list(4)
    )
    prior_turns.reverse()
    conversation_ctx = "\n".join(
        f"User: {t.get('message', '')[:300]}\nCopilot: {t.get('answer', '')[:450]}"
        for t in prior_turns
    )

    chunks = await retrieve_chunks(
        db=db,
        vector_store=vector_store,
        owner_id=owner_id,
        query=payload.message,
        project_id=payload.project_id,
        mode=payload.retrieval_mode,
        top_k=payload.top_k,
    )

    answer, answer_mode, citations = generate_grounded_answer(
        question=payload.message,
        chunks=chunks,
        settings=settings,
        dashboard_context=dashboard_ctx,
        ml_context=ml_ctx,
        shap_context=shap_ctx,
        recommendations_context=recs_ctx,
        conversation_context=conversation_ctx,
    )

    now = utc_now()
    turn_doc = {
        "owner_id": owner_id,
        "session_id": session_id,
        "project_id": payload.project_id,
        "message": payload.message,
        "answer": answer,
        "answer_mode": answer_mode,
        "citations": [c.model_dump() for c in citations],
        "shap_highlights": [s.model_dump() for s in shap_highlights],
        "recommendations": [r.model_dump() for r in recommendations],
        "created_at": now,
    }
    await db["chat_messages"].insert_one(turn_doc)

    return ChatAskResponse(
        session_id=session_id,
        message=payload.message,
        answer=answer,
        answer_mode=answer_mode,
        gemini_configured=settings.is_gemini_configured(),
        project_id=payload.project_id,
        citations=citations,
        dashboard_snapshot=dashboard_snapshot,
        ml_snapshot=ml_snapshot,
        shap_highlights=shap_highlights,
        recommendations=recommendations,
        created_at=now,
    )


@router.get("/history", response_model=list[ChatHistoryItem])
async def get_chat_history(
    project_id: str | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=100),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> list[ChatHistoryItem]:
    """Return recent Copilot chat history scoped to the authenticated user."""
    owner_id = current_user["id"]
    query: dict[str, Any] = {"owner_id": owner_id}
    if project_id:
        await get_owned_project(db, project_id, owner_id)
        query["project_id"] = project_id

    docs = await db["chat_messages"].find(query).sort("created_at", -1).to_list(limit)
    docs.reverse()
    return [
        ChatHistoryItem(
            id=str(d["_id"]),
            session_id=d["session_id"],
            project_id=d.get("project_id"),
            message=d["message"],
            answer=d["answer"],
            answer_mode=d.get("answer_mode", "extractive_evidence"),
            citations=[CitationItem(**c) for c in d.get("citations", [])],
            shap_highlights=[ShapHighlight(**s) for s in d.get("shap_highlights", [])],
            recommendations=[RecommendationItem(**r) for r in d.get("recommendations", [])],
            created_at=d["created_at"],
        )
        for d in docs
    ]


@router.delete("/history")
async def clear_chat_history(
    project_id: str | None = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> dict[str, Any]:
    """Delete Copilot chat history scoped to the authenticated user (and optional project)."""
    owner_id = current_user["id"]
    query: dict[str, Any] = {"owner_id": owner_id}
    if project_id:
        await get_owned_project(db, project_id, owner_id)
        query["project_id"] = project_id
    res = await db["chat_messages"].delete_many(query)
    return {
        "message": "Chat history cleared successfully.",
        "deleted_count": res.deleted_count,
    }
