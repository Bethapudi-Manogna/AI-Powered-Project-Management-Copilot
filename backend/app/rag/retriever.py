"""Hybrid retrieval engine combining BM25, ChromaDB semantic search, and RRF."""

from typing import Any

from rank_bm25 import BM25Okapi

from app.documents.parser import tokenize_for_bm25
from app.rag.schemas import RetrievalMode, RetrievedChunk
from app.rag.vector_store import VectorStoreManager

DEFAULT_RRF_K = 60


def bm25_rank_chunks(
    query: str,
    chunk_docs: list[dict[str, Any]],
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Score and rank chunk documents using BM25Okapi."""
    if not chunk_docs:
        return []
    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

    corpus_tokens = [
        doc.get("tokens") or tokenize_for_bm25(doc.get("text", ""))
        for doc in chunk_docs
    ]
    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(query_tokens)
    query_token_set = set(query_tokens)

    scored_indices: list[tuple[int, float]] = []
    for idx, score in enumerate(scores):
        s = float(score)
        if s > 0.0:
            scored_indices.append((idx, s))
        elif len(chunk_docs) <= 3:
            overlap = len(query_token_set & set(corpus_tokens[idx]))
            if overlap > 0:
                scored_indices.append((idx, round(0.01 * overlap, 5)))
    scored_indices.sort(key=lambda pair: pair[1], reverse=True)

    hits: list[dict[str, Any]] = []
    for rank, (idx, score) in enumerate(scored_indices[:top_n], start=1):
        doc = chunk_docs[idx]
        hits.append(
            {
                "chunk_id": doc["chunk_id"],
                "document_id": doc["document_id"],
                "project_id": doc["project_id"],
                "filename": doc["filename"],
                "page_number": int(doc["page_number"]),
                "chunk_index": int(doc["chunk_index"]),
                "text": doc["text"],
                "rank": rank,
                "score": round(score, 5),
            }
        )
    return hits


def reciprocal_rank_fusion(
    bm25_hits: list[dict[str, Any]],
    semantic_hits: list[dict[str, Any]],
    *,
    mode: RetrievalMode = "hybrid",
    k_rrf: int = DEFAULT_RRF_K,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse BM25 and semantic rankings via Reciprocal Rank Fusion (RRF)."""
    merged: dict[str, dict[str, Any]] = {}

    if mode in {"bm25", "hybrid"}:
        for hit in bm25_hits:
            cid = hit["chunk_id"]
            entry = merged.setdefault(
                cid,
                {
                    "chunk_id": cid,
                    "document_id": hit["document_id"],
                    "project_id": hit["project_id"],
                    "filename": hit["filename"],
                    "page_number": int(hit["page_number"]),
                    "chunk_index": int(hit["chunk_index"]),
                    "text": hit["text"],
                    "bm25_score": None,
                    "bm25_rank": None,
                    "semantic_score": None,
                    "semantic_rank": None,
                    "rrf_score": 0.0,
                },
            )
            entry["bm25_score"] = hit["score"]
            entry["bm25_rank"] = hit["rank"]
            entry["rrf_score"] += 1.0 / (k_rrf + hit["rank"])

    if mode in {"semantic", "hybrid"}:
        for hit in semantic_hits:
            cid = hit["chunk_id"]
            meta = hit.get("metadata", {})
            entry = merged.setdefault(
                cid,
                {
                    "chunk_id": cid,
                    "document_id": hit.get("document_id") or meta.get("document_id", ""),
                    "project_id": hit.get("project_id") or meta.get("project_id", ""),
                    "filename": hit.get("filename") or meta.get("filename", ""),
                    "page_number": int(hit.get("page_number") or meta.get("page_number", 1)),
                    "chunk_index": int(hit.get("chunk_index") or meta.get("chunk_index", 0)),
                    "text": hit["text"],
                    "bm25_score": None,
                    "bm25_rank": None,
                    "semantic_score": None,
                    "semantic_rank": None,
                    "rrf_score": 0.0,
                },
            )
            entry["semantic_score"] = hit["score"]
            entry["semantic_rank"] = hit["rank"]
            entry["rrf_score"] += 1.0 / (k_rrf + hit["rank"])

    ranked = sorted(
        merged.values(),
        key=lambda item: (
            item["rrf_score"],
            item["semantic_score"] or 0.0,
            item["bm25_score"] or 0.0,
        ),
        reverse=True,
    )

    return [
        RetrievedChunk(
            chunk_id=item["chunk_id"],
            document_id=item["document_id"],
            project_id=item["project_id"],
            filename=item["filename"],
            page_number=item["page_number"],
            chunk_index=item["chunk_index"],
            text=item["text"],
            bm25_score=item["bm25_score"],
            bm25_rank=item["bm25_rank"],
            semantic_score=item["semantic_score"],
            semantic_rank=item["semantic_rank"],
            rrf_score=round(item["rrf_score"], 6),
        )
        for item in ranked[:top_k]
    ]


async def retrieve_chunks(
    *,
    db: Any,
    vector_store: VectorStoreManager,
    owner_id: str,
    query: str,
    project_id: str | None = None,
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Run user- and project-scoped retrieval across BM25, ChromaDB, or Hybrid RRF."""
    candidate_limit = max(top_k * 3, 15)

    bm25_hits: list[dict[str, Any]] = []
    if mode in {"bm25", "hybrid"}:
        mongo_filter: dict[str, Any] = {"owner_id": owner_id}
        if project_id:
            mongo_filter["project_id"] = project_id
        chunk_docs = await db["document_chunks"].find(mongo_filter).to_list(None)
        bm25_hits = bm25_rank_chunks(query, chunk_docs, top_n=candidate_limit)

    semantic_hits: list[dict[str, Any]] = []
    if mode in {"semantic", "hybrid"}:
        # Ensure ChromaDB index reflects persisted MongoDB chunks after ephemeral container restarts
        await vector_store.sync_missing_from_db(
            db,
            owner_id=owner_id,
            project_id=project_id,
        )
        semantic_hits = vector_store.query(
            query_text=query,
            owner_id=owner_id,
            project_id=project_id,
            n_results=candidate_limit,
        )

    return reciprocal_rank_fusion(
        bm25_hits,
        semantic_hits,
        mode=mode,
        top_k=top_k,
    )
