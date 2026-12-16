"""Hybrid RAG search, document Q&A with citations, and evidence-based insights API."""

from datetime import date
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query

from app.auth.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.utils import get_owned_project, utc_today
from app.ml.service import EffortOverrunPredictor, get_predictor
from app.rag.qa_service import build_project_insights, generate_grounded_answer
from app.rag.retriever import retrieve_chunks
from app.rag.schemas import (
    ProjectInsightsResponse,
    RagAskRequest,
    RagAskResponse,
    RagSearchRequest,
    RagSearchResponse,
)
from app.rag.vector_store import VectorStoreManager, get_vector_store

router = APIRouter(prefix="/rag", tags=["rag"])
ROOT_DIR = Path(__file__).resolve().parents[3]


@router.get("/benchmark")
async def get_rag_benchmark(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Return saved Phase 5, Phase 7, and Phase 9 RAG evaluation metrics."""
    _ = current_user
    expanded_path = ROOT_DIR / "research" / "evaluation" / "phase5_rag_expanded_metrics.json"
    baseline_path = ROOT_DIR / "research" / "evaluation" / "phase5_rag_metrics.json"
    phase7_path = ROOT_DIR / "research" / "evaluation" / "phase7_rag_metrics.json"
    phase9_path = ROOT_DIR / "research" / "evaluation" / "phase9_comparative_eval.json"
    payload: dict[str, Any] = {}
    if expanded_path.exists():
        data = json.loads(expanded_path.read_text(encoding="utf-8"))
        payload["expanded"] = {
            "corpus_stats": data.get("corpus_stats", {}),
            "modes": {m: data["modes"][m]["summary"] for m in data.get("modes", {})},
        }
    if baseline_path.exists():
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
        payload["initial"] = {
            "corpus_stats": data.get("corpus_stats", {}),
            "modes": {m: data["modes"][m]["summary"] for m in data.get("modes", {})},
        }
    if phase7_path.exists():
        data = json.loads(phase7_path.read_text(encoding="utf-8"))
        payload["phase7"] = {
            "modes": {m: data["modes"][m].get("summary", {}) for m in data.get("modes", {})},
            "gemini_qa": (data.get("gemini_evaluation") or {}).get("live_summary", {}),
        }
    if phase9_path.exists():
        data = json.loads(phase9_path.read_text(encoding="utf-8"))
        payload["phase9_comparative"] = {
            "table3_head_to_head": data.get("table3_head_to_head", {}),
            "full_28_summary": data.get("full_28_summary", {}),
        }
    return payload


@router.post("/search", response_model=RagSearchResponse)
async def search_documents(
    payload: RagSearchRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
    vector_store: VectorStoreManager = Depends(get_vector_store),
) -> RagSearchResponse:
    """Retrieve matching PDF chunks using BM25, Semantic, or Hybrid RRF search."""
    owner_id = current_user["id"]
    if payload.project_id:
        await get_owned_project(db, payload.project_id, owner_id)

    hits = await retrieve_chunks(
        db=db,
        vector_store=vector_store,
        owner_id=owner_id,
        query=payload.query,
        project_id=payload.project_id,
        mode=payload.mode,
        top_k=payload.top_k,
    )
    return RagSearchResponse(
        query=payload.query,
        mode=payload.mode,
        project_id=payload.project_id,
        results=hits,
    )


@router.post("/ask", response_model=RagAskResponse)
async def ask_documents(
    payload: RagAskRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Any = Depends(get_db),
    vector_store: VectorStoreManager = Depends(get_vector_store),
) -> RagAskResponse:
    """Answer a question using Hybrid RAG evidence and page-level citations."""
    owner_id = current_user["id"]
    dashboard_ctx = ""
    if payload.project_id:
        project = await get_owned_project(db, payload.project_id, owner_id)
        tasks = await db["tasks"].find({"owner_id": owner_id, "project_id": payload.project_id}).to_list(None)
        today = utc_today()
        overdue = sum(
            1
            for t in tasks
            if t.get("status") != "completed" and date.fromisoformat(t["deadline"]) < today
        )
        dashboard_ctx = f"Project '{project['name']}' has {len(tasks)} tasks ({overdue} overdue)."

    chunks = await retrieve_chunks(
        db=db,
        vector_store=vector_store,
        owner_id=owner_id,
        query=payload.question,
        project_id=payload.project_id,
        mode=payload.mode,
        top_k=payload.top_k,
    )
    answer, answer_mode, citations = generate_grounded_answer(
        question=payload.question,
        chunks=chunks,
        settings=settings,
        dashboard_context=dashboard_ctx,
    )
    return RagAskResponse(
        question=payload.question,
        answer=answer,
        answer_mode=answer_mode,
        gemini_configured=settings.is_gemini_configured(),
        retrieval_mode=payload.mode,
        citations=citations,
        retrieved_chunks=chunks,
    )


@router.get("/projects/{project_id}/insights", response_model=ProjectInsightsResponse)
async def get_project_insights(
    project_id: str,
    focus_query: str = Query(
        default="project risks delays milestones deliverables mitigation dependencies"
    ),
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Any = Depends(get_db),
    vector_store: VectorStoreManager = Depends(get_vector_store),
    predictor: EffortOverrunPredictor = Depends(get_predictor),
) -> ProjectInsightsResponse:
    """Generate evidence-based project insights combining tasks, ML/SHAP, and PDFs."""
    owner_id = current_user["id"]
    project = await get_owned_project(db, project_id, owner_id)
    tasks = await db["tasks"].find({"owner_id": owner_id, "project_id": project_id}).to_list(None)
    today = utc_today()

    total = len(tasks)
    overdue = sum(
        1
        for t in tasks
        if t.get("status") != "completed" and date.fromisoformat(t["deadline"]) < today
    )
    blocked = sum(1 for t in tasks if t.get("status") == "blocked")
    avg_progress = round(sum(int(t.get("progress", 0)) for t in tasks) / total, 1) if total else 0.0

    ml_assessment = predictor.predict_project(project, tasks).model_dump()
    chunks = await retrieve_chunks(
        db=db,
        vector_store=vector_store,
        owner_id=owner_id,
        query=focus_query,
        project_id=project_id,
        mode="hybrid",
        top_k=5,
    )

    summary, insights, answer_mode, citations = build_project_insights(
        project_name=project["name"],
        task_stats={
            "total_tasks": total,
            "overdue_tasks": overdue,
            "blocked_tasks": blocked,
            "avg_progress": avg_progress,
        },
        ml_assessment=ml_assessment,
        chunks=chunks,
        settings=settings,
    )
    return ProjectInsightsResponse(
        project_id=project_id,
        project_name=project["name"],
        answer_mode=answer_mode,
        summary=summary,
        insights=insights,
        citations=citations,
        ml_risk_summary={
            "project_risk_level": ml_assessment["project_risk_level"],
            "project_risk_score": ml_assessment["project_risk_score"],
            "high_risk_tasks": ml_assessment["high_risk_tasks"],
            "critical_risk_tasks": ml_assessment["critical_risk_tasks"],
            "overdue_tasks": ml_assessment["overdue_tasks"],
        },
    )
