"""Pydantic schemas for Hybrid RAG retrieval, citations, Q&A, and insights."""

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid", "bm25", "semantic"]


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    project_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    bm25_score: float | None = None
    bm25_rank: int | None = None
    semantic_score: float | None = None
    semantic_rank: int | None = None
    rrf_score: float


class CitationItem(BaseModel):
    citation_label: str
    document_id: str
    filename: str
    page_number: int
    chunk_id: str
    excerpt: str
    score: float


class RagSearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    project_id: str | None = None
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class RagSearchResponse(BaseModel):
    query: str
    mode: RetrievalMode
    project_id: str | None = None
    results: list[RetrievedChunk]


class RagAskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    project_id: str | None = None
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=12)


class RagAskResponse(BaseModel):
    question: str
    answer: str
    answer_mode: Literal["gemini", "extractive_evidence"]
    gemini_configured: bool
    retrieval_mode: RetrievalMode
    citations: list[CitationItem]
    retrieved_chunks: list[RetrievedChunk]


class EvidenceInsightItem(BaseModel):
    title: str
    category: str
    severity: Literal["low", "medium", "high", "critical"]
    insight: str
    recommendation: str
    citations: list[CitationItem]


class ProjectInsightsResponse(BaseModel):
    project_id: str
    project_name: str
    answer_mode: Literal["gemini", "extractive_evidence"]
    summary: str
    insights: list[EvidenceInsightItem]
    citations: list[CitationItem]
    ml_risk_summary: dict[str, Any] | None = None
