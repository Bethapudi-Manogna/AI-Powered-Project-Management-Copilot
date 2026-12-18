"""Reproducible Phase 5 RAG retrieval ablation: BM25 vs. Semantic (ChromaDB) vs. Hybrid RRF.

Evaluates Recall@K, Precision@K, and Mean Reciprocal Rank (MRR) at K in {1, 3, 5}
using the exact production chunking, BM25Okapi, ChromaDB, and RRF code paths
over a versioned, curated multi-document PM engineering corpus.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.documents.parser import ExtractedPage, chunk_extracted_pages, tokenize_for_bm25  # noqa: E402
from app.rag.retriever import bm25_rank_chunks, reciprocal_rank_fusion  # noqa: E402
from app.rag.vector_store import VectorStoreManager  # noqa: E402

# Curated multi-page PM & software engineering corpus (explicitly labeled benchmark corpus)
BENCHMARK_DOCUMENTS: list[dict[str, Any]] = [
    {
        "document_id": "doc_charter",
        "filename": "Enterprise_ERP_Charter.pdf",
        "pages": [
            (
                1,
                "Project Charter ERP-2026: The migration program consolidates legacy billing, "
                "inventory ledger, and payroll workflows onto cloud microservices. Executive sponsor "
                "is Priya Nair. Target go-live window is Q4 with strict audit compliance under ISO-27001. "
                "Budget cap is 450,000 USD with a mandatory 15 percent contingency reserve.",
            ),
            (
                2,
                "Milestone Gate Review Policy: Phase gates G1, G2, and G3 require sign-off from "
                "Database Architecture and Security Operations. Any task exceeding 24 planned hours "
                "must be decomposed into sub-deliverables no larger than 12 hours before sprint entry.",
            ),
        ],
    },
    {
        "document_id": "doc_risk",
        "filename": "Schedule_Risk_Mitigation_Playbook.pdf",
        "pages": [
            (
                1,
                "Upstream Dependency Bottlenecks: Critical path slippage commonly occurs when "
                "data-pipeline schema freezes are delayed by external vendor APIs. Mitigation rule "
                "PM-R04 mandates decoupling schema adapters via mock contract stubs and running "
                "parallel integration verification.",
            ),
            (
                2,
                "Overrun Thresholds and Escalation Matrix: Effort overrun probability tiers are "
                "Low below 30 percent, Medium from 30 to 55 percent, High from 55 to 75 percent, "
                "and Critical at 75 percent or above. Critical items trigger daily standup triage "
                "and reallocation of low-priority backlog work.",
            ),
        ],
    },
    {
        "document_id": "doc_security",
        "filename": "Platform_Security_Architecture.pdf",
        "pages": [
            (
                1,
                "Authentication and Token Revocation: User sessions rely on HS256 signed JWTs "
                "with unique jti identifiers. Upon logout, the jti claim is persisted into the "
                "revoked_tokens TTL collection in MongoDB so compromised or logged-out tokens are "
                "immediately rejected with HTTP 401.",
            ),
            (
                2,
                "Tenant and User Data Isolation: Every project, task, uploaded PDF document, and "
                "vector chunk carries an immutable owner_id metadata tag. API handlers enforce "
                "ownership validation prior to returning records, raising HTTP 403 on cross-user access.",
            ),
        ],
    },
    {
        "document_id": "doc_rag",
        "filename": "Hybrid_Retrieval_Spec.pdf",
        "pages": [
            (
                1,
                "Hybrid Search Fusion Formula: Lexical matches are scored using BM25Okapi over "
                "lowercased alphanumeric tokens while semantic similarity uses dense embeddings "
                "in ChromaDB. Rankings are combined via Reciprocal Rank Fusion with constant k=60.",
            ),
            (
                2,
                "Citation Grounding Standard: Every generated response must attach inline page "
                "references formatted as [filename, p.X] and refrain from fabricating figures "
                "when retrieved context does not support a claim.",
            ),
        ],
    },
]

# Ground-truth evaluation queries (mix of exact-term lexical and conceptual paraphrase queries)
EVAL_QUERIES: list[dict[str, Any]] = [
    {
        "qid": "Q01",
        "type": "lexical",
        "query": "ISO-27001 budget cap 450,000 USD contingency reserve",
        "relevant": ["doc_charter:p1"],
    },
    {
        "qid": "Q02",
        "type": "semantic",
        "query": "How large can a work item be before it must be broken down into smaller tasks?",
        "relevant": ["doc_charter:p2"],
    },
    {
        "qid": "Q03",
        "type": "lexical",
        "query": "PM-R04 mock contract stubs vendor APIs",
        "relevant": ["doc_risk:p1"],
    },
    {
        "qid": "Q04",
        "type": "semantic",
        "query": "What happens when upstream blockers delay downstream schedule progress?",
        "relevant": ["doc_risk:p1"],
    },
    {
        "qid": "Q05",
        "type": "semantic",
        "query": "At what probability percentage does a task enter the Critical risk category?",
        "relevant": ["doc_risk:p2"],
    },
    {
        "qid": "Q06",
        "type": "lexical",
        "query": "revoked_tokens TTL collection jti claim HS256",
        "relevant": ["doc_security:p1"],
    },
    {
        "qid": "Q07",
        "type": "semantic",
        "query": "How does the platform invalidate a user session after they sign out?",
        "relevant": ["doc_security:p1"],
    },
    {
        "qid": "Q08",
        "type": "semantic",
        "query": "How do we stop one user from reading another user's private files?",
        "relevant": ["doc_security:p2"],
    },
    {
        "qid": "Q09",
        "type": "lexical",
        "query": "BM25Okapi Reciprocal Rank Fusion k=60 ChromaDB",
        "relevant": ["doc_rag:p1"],
    },
    {
        "qid": "Q10",
        "type": "semantic",
        "query": "What formatting rule must answers follow when citing PDF pages?",
        "relevant": ["doc_rag:p2"],
    },
    {
        "qid": "Q11",
        "type": "lexical",
        "query": "Priya Nair ERP-2026 legacy billing payroll",
        "relevant": ["doc_charter:p1"],
    },
    {
        "qid": "Q12",
        "type": "semantic",
        "query": "Who approves milestone gates G1, G2, and G3?",
        "relevant": ["doc_charter:p2"],
    },
]


def _recall_at_k(retrieved_doc_pages: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = set(retrieved_doc_pages[:k])
    return len(top & relevant) / len(relevant)


def _precision_at_k(retrieved_doc_pages: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved_doc_pages[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant) / k


def _mrr(retrieved_doc_pages: list[str], relevant: set[str]) -> float:
    for idx, item in enumerate(retrieved_doc_pages, start=1):
        if item in relevant:
            return 1.0 / idx
    return 0.0


def run_rag_evaluation() -> dict[str, Any]:
    """Index benchmark corpus and compare BM25, Semantic, and Hybrid RRF retrieval."""
    eval_dir = ROOT_DIR / "research" / "evaluation"
    paper_dir = ROOT_DIR / "research" / "paper_artifacts"
    eval_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)

    owner_id = "eval_user"
    project_id = "eval_project"
    vector_store = VectorStoreManager(in_memory=True)

    mongo_chunks: list[dict[str, Any]] = []
    chroma_ids: list[str] = []
    chroma_texts: list[str] = []
    chroma_metas: list[dict[str, Any]] = []

    for doc in BENCHMARK_DOCUMENTS:
        pages = [ExtractedPage(page_number=pno, text=txt) for pno, txt in doc["pages"]]
        chunks = chunk_extracted_pages(pages, chunk_words=120, overlap_words=20)
        for ch in chunks:
            cid = f"{doc['document_id']}:p{ch.page_number}:c{ch.chunk_index}"
            mongo_chunks.append(
                {
                    "chunk_id": cid,
                    "document_id": doc["document_id"],
                    "project_id": project_id,
                    "owner_id": owner_id,
                    "filename": doc["filename"],
                    "page_number": ch.page_number,
                    "chunk_index": ch.chunk_index,
                    "text": ch.text,
                    "tokens": tokenize_for_bm25(ch.text),
                }
            )
            chroma_ids.append(cid)
            chroma_texts.append(ch.text)
            chroma_metas.append(
                {
                    "document_id": doc["document_id"],
                    "owner_id": owner_id,
                    "project_id": project_id,
                    "filename": doc["filename"],
                    "page_number": int(ch.page_number),
                    "chunk_index": int(ch.chunk_index),
                }
            )

    vector_store.add_chunks(chunk_ids=chroma_ids, texts=chroma_texts, metadatas=chroma_metas)

    modes = ("bm25", "semantic", "hybrid")
    ks = (1, 3, 5)
    mode_results: dict[str, Any] = {}

    for mode in modes:
        per_query: list[dict[str, Any]] = []
        for q in EVAL_QUERIES:
            relevant = set(q["relevant"])
            bm25_hits = (
                bm25_rank_chunks(q["query"], mongo_chunks, top_n=10)
                if mode in {"bm25", "hybrid"}
                else []
            )
            sem_hits = (
                vector_store.query(
                    query_text=q["query"],
                    owner_id=owner_id,
                    project_id=project_id,
                    n_results=10,
                )
                if mode in {"semantic", "hybrid"}
                else []
            )
            fused = reciprocal_rank_fusion(bm25_hits, sem_hits, mode=mode, top_k=5)
            # Deduplicate at (document_id:p{page}) granularity matching ground truth
            seen_pages: list[str] = []
            for item in fused:
                key = f"{item.document_id}:p{item.page_number}"
                if key not in seen_pages:
                    seen_pages.append(key)

            q_metrics = {
                "qid": q["qid"],
                "type": q["type"],
                "mrr": round(_mrr(seen_pages, relevant), 4),
            }
            for k in ks:
                q_metrics[f"recall@{k}"] = round(_recall_at_k(seen_pages, relevant, k), 4)
                q_metrics[f"precision@{k}"] = round(_precision_at_k(seen_pages, relevant, k), 4)
            per_query.append(q_metrics)

        summary: dict[str, Any] = {
            "mrr": round(float(np.mean([m["mrr"] for m in per_query])), 4),
        }
        for k in ks:
            summary[f"recall@{k}"] = round(float(np.mean([m[f"recall@{k}"] for m in per_query])), 4)
            summary[f"precision@{k}"] = round(
                float(np.mean([m[f"precision@{k}"] for m in per_query])), 4
            )
        mode_results[mode] = {"summary": summary, "per_query": per_query}
        print(
            f"[{mode.upper():8s}] MRR={summary['mrr']:.4f} | "
            f"R@1={summary['recall@1']:.4f}, R@3={summary['recall@3']:.4f}, R@5={summary['recall@5']:.4f} | "
            f"P@1={summary['precision@1']:.4f}, P@3={summary['precision@3']:.4f}, P@5={summary['precision@5']:.4f}"
        )

    # Save comparison plot
    metric_keys = ["mrr", "recall@1", "recall@3", "recall@5", "precision@1", "precision@3"]
    labels = ["MRR", "Recall@1", "Recall@3", "Recall@5", "Precision@1", "Precision@3"]
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    colors = {"bm25": "#64748b", "semantic": "#0284c7", "hybrid": "#2563eb"}
    for idx, mode in enumerate(modes):
        vals = [mode_results[mode]["summary"][k] for k in metric_keys]
        ax.bar(x + (idx - 1) * width, vals, width, label=mode.upper(), color=colors[mode])

    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("RAG Retrieval Ablation: BM25 vs. Semantic (ChromaDB) vs. Hybrid RRF")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "rag_ablation_comparison.png", dpi=180)
    plt.close(fig)

    report = {
        "experiment": "Phase 5: RAG Retrieval Ablation (BM25 vs. Semantic vs. Hybrid RRF)",
        "corpus_source_type": "curated_benchmark_corpus",
        "corpus_stats": {
            "documents": len(BENCHMARK_DOCUMENTS),
            "pages": sum(len(d["pages"]) for d in BENCHMARK_DOCUMENTS),
            "chunks": len(mongo_chunks),
            "queries": len(EVAL_QUERIES),
            "lexical_queries": sum(1 for q in EVAL_QUERIES if q["type"] == "lexical"),
            "semantic_queries": sum(1 for q in EVAL_QUERIES if q["type"] == "semantic"),
        },
        "rrf_k": 60,
        "embedding_model": "ChromaDB Default (all-MiniLM-L6-v2 ONNX)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "modes": mode_results,
    }
    (eval_dir / "phase5_rag_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    run_rag_evaluation()
