"""Citation-grounded Gemini answer generation and evidence-based project insights."""

import logging
from typing import Any

from google import genai

from app.core.config import Settings
from app.rag.schemas import (
    CitationItem,
    EvidenceInsightItem,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_MODEL_CANDIDATES = (DEFAULT_GEMINI_MODEL, "gemini-flash-lite-latest")


def chunks_to_citations(chunks: list[RetrievedChunk]) -> list[CitationItem]:
    """Convert retrieved chunks into structured page-level citations."""
    citations: list[CitationItem] = []
    for ch in chunks:
        excerpt = ch.text[:220].strip()
        if len(ch.text) > 220:
            excerpt += "..."
        citations.append(
            CitationItem(
                citation_label=f"[{ch.filename}, p.{ch.page_number}]",
                document_id=ch.document_id,
                filename=ch.filename,
                page_number=ch.page_number,
                chunk_id=ch.chunk_id,
                excerpt=excerpt,
                score=ch.rrf_score,
            )
        )
    return citations


def _format_evidence_block(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No uploaded PDF passages matched this query."
    lines: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        lines.append(
            f"[Evidence {idx}] Source: {ch.filename}, Page: {ch.page_number}\n{ch.text}"
        )
    return "\n\n".join(lines)


def _generate_with_gemini(prompt: str, settings: Settings) -> str | None:
    if not settings.is_gemini_configured():
        return None
    client = genai.Client(api_key=settings.GEMINI_API_KEY)
    for model_name in GEMINI_MODEL_CANDIDATES:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            text = (response.text or "").strip()
            if text:
                return text
        except Exception as exc:  # pragma: no cover - external API dependent
            logger.warning(
                "Gemini generation failed on %s (%s); trying next candidate.",
                model_name,
                exc.__class__.__name__,
            )
    logger.warning("All Gemini candidates failed; falling back to extractive evidence.")
    return None


def generate_grounded_answer(
    *,
    question: str,
    chunks: list[RetrievedChunk],
    settings: Settings,
    dashboard_context: str = "",
    ml_context: str = "",
    shap_context: str = "",
    recommendations_context: str = "",
    conversation_context: str = "",
) -> tuple[str, str, list[CitationItem]]:
    """Generate a citation-grounded answer using Gemini or honest extractive fallback."""
    citations = chunks_to_citations(chunks)
    evidence_block = _format_evidence_block(chunks)

    prompt = f"""You are an AI Project Management Copilot.
Answer the user's question accurately and concisely using ONLY the verified project data, ML risk outputs, SHAP explanations, corrective recommendations, and retrieved PDF evidence below.
Rules:
1. For every claim supported by a PDF document, include an inline page-level citation in the exact format [<filename>, p.<page_number>].
2. Distinguish clearly between ML Effort Overrun Risk (trained on Jira effort data, advisory only) and calendar deadline overdue status.
3. Never invent numbers, deadlines, tasks, or page citations that are not present in the context.
4. If the evidence does not contain the answer, state what is missing.

{f"PROJECT DASHBOARD CONTEXT:\n{dashboard_context}\n" if dashboard_context else ""}
{f"ML RISK CONTEXT:\n{ml_context}\n" if ml_context else ""}
{f"SHAP EXPLANATIONS:\n{shap_context}\n" if shap_context else ""}
{f"CORRECTIVE RECOMMENDATIONS:\n{recommendations_context}\n" if recommendations_context else ""}
{f"RECENT CONVERSATION HISTORY:\n{conversation_context}\n" if conversation_context else ""}
RETRIEVED DOCUMENT EVIDENCE:
{evidence_block}

USER QUESTION:
{question}
"""

    gemini_text = _generate_with_gemini(prompt, settings)
    if gemini_text:
        return gemini_text, "gemini", citations

    parts: list[str] = []
    if dashboard_context:
        parts.append(f"**Project Snapshot:** {dashboard_context}")
    if ml_context:
        parts.append(f"**ML Effort-Overrun Summary:** {ml_context}")
    if shap_context:
        parts.append(f"**Top SHAP Drivers:** {shap_context}")
    if recommendations_context:
        parts.append(f"**Corrective Recommendations:** {recommendations_context}")

    if chunks:
        top_snippets = "\n".join(
            f"- **[{c.filename}, p.{c.page_number}]:** {c.text[:260]}{'...' if len(c.text) > 260 else ''}"
            for c in chunks[:3]
        )
        parts.append(f"**Top Document Evidence:**\n{top_snippets}")
    else:
        parts.append("No matching PDF passages were found for this query in the selected scope.")

    if not settings.is_gemini_configured():
        parts.append(
            "_Note: GEMINI_API_KEY is not configured in `.env`, so grounded extractive evidence, SHAP drivers, and citations are shown instead of generative synthesis._"
        )

    return "\n\n".join(parts), "extractive_evidence", citations


def build_project_insights(
    *,
    project_name: str,
    task_stats: dict[str, Any],
    ml_assessment: dict[str, Any] | None,
    chunks: list[RetrievedChunk],
    settings: Settings,
) -> tuple[str, list[EvidenceInsightItem], str, list[CitationItem]]:
    """Produce structured evidence-based project insights combining docs, tasks, and ML."""
    citations = chunks_to_citations(chunks)
    insights: list[EvidenceInsightItem] = []

    overdue = int(task_stats.get("overdue_tasks", 0))
    blocked = int(task_stats.get("blocked_tasks", 0))
    total = int(task_stats.get("total_tasks", 0))
    avg_prog = float(task_stats.get("avg_progress", 0.0))

    if overdue > 0 or blocked > 0:
        insights.append(
            EvidenceInsightItem(
                title="Schedule & Blocker Pressure Detected",
                category="Schedule & Execution",
                severity="critical" if overdue > 0 else "high",
                insight=(
                    f"{project_name} currently has {overdue} overdue task(s) and {blocked} blocked "
                    f"task(s) out of {total} total tasks (avg progress {avg_prog:.1f}%)."
                ),
                recommendation="Prioritize overdue and blocked items in the next sprint triage and re-baseline affected milestones.",
                citations=citations[:2],
            )
        )

    if ml_assessment:
        high_crit = int(ml_assessment.get("high_risk_tasks", 0)) + int(
            ml_assessment.get("critical_risk_tasks", 0)
        )
        risk_lvl = ml_assessment.get("project_risk_level", "Low")
        score_pct = float(ml_assessment.get("project_risk_score", 0.0)) * 100
        insights.append(
            EvidenceInsightItem(
                title=f"ML Effort Overrun Risk: {risk_lvl}",
                category="ML Risk & SHAP",
                severity="high" if risk_lvl in {"High", "Critical"} else "medium" if risk_lvl == "Medium" else "low",
                insight=(
                    f"Composite effort-overrun score is {score_pct:.1f}% across open tasks "
                    f"({high_crit} High/Critical risk task(s))."
                ),
                recommendation=(
                    ml_assessment["project_recommendations"][0]["action"]
                    if ml_assessment.get("project_recommendations")
                    else "Review top SHAP-flagged tasks and decompose large estimates."
                ),
                citations=citations[:2],
            )
        )

    if chunks:
        top_chunk = chunks[0]
        insights.append(
            EvidenceInsightItem(
                title="Document-Backed Governance Alignment",
                category="Document Evidence",
                severity="medium",
                insight=(
                    f"Relevant guidance in [{top_chunk.filename}, p.{top_chunk.page_number}]: "
                    f"\"{top_chunk.text[:210]}{'...' if len(top_chunk.text) > 210 else ''}\""
                ),
                recommendation=(
                    f"Cross-check active deliverables and risk controls against "
                    f"[{top_chunk.filename}, p.{top_chunk.page_number}]."
                ),
                citations=citations[:3],
            )
        )

    if not insights:
        insights.append(
            EvidenceInsightItem(
                title="Insufficient Project Data for Insights",
                category="Onboarding",
                severity="low",
                insight="Add tasks or upload project PDFs to generate evidence-based insights.",
                recommendation="Upload a project charter/requirements PDF and import tasks via CSV.",
                citations=[],
            )
        )

    dashboard_summary = (
        f"Project '{project_name}': {total} tasks, {overdue} overdue, {blocked} blocked, "
        f"average progress {avg_prog:.1f}%."
    )
    ml_summary = (
        f"Project risk tier {ml_assessment['project_risk_level']} "
        f"(score {ml_assessment['project_risk_score']*100:.1f}%)."
        if ml_assessment
        else ""
    )

    summary_text, answer_mode, _ = generate_grounded_answer(
        question=(
            f"Provide a concise executive risk and milestone summary for project '{project_name}' "
            "grounded in the dashboard metrics, ML effort-overrun assessment, and document citations."
        ),
        chunks=chunks,
        settings=settings,
        dashboard_context=dashboard_summary,
        ml_context=ml_summary,
    )
    return summary_text, insights, answer_mode, citations
