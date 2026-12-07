"""Phase 7 Independent RAG Evaluation, Latency Benchmark, and Gemini Evaluation Harness.

Uses a completely new, independently prepared 8-document (24-page) corpus
and 24 retrieval queries + 4 unanswerable hallucination-trap questions.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.documents.parser import ExtractedPage, chunk_extracted_pages, tokenize_for_bm25  # noqa: E402
from app.rag.qa_service import DEFAULT_GEMINI_MODEL, generate_grounded_answer  # noqa: E402
from app.rag.retriever import bm25_rank_chunks, reciprocal_rank_fusion  # noqa: E402
from app.rag.vector_store import VectorStoreManager  # noqa: E402

INDEPENDENT_CORPUS: list[dict[str, Any]] = [
    {
        "document_id": "ind_dist",
        "filename": "Distributed_Systems_RFC_014.pdf",
        "pages": [
            (1, "RFC-014 Consensus Partition Handling: Leader leases expire after 12 seconds under Raft heartbeat loss to prevent split-brain writes."),
            (2, "Idempotency Keys: Payment mutating RPCs require a 128-bit UUIDv4 idempotency-key stored in Redis for 48 hours."),
            (3, "Backpressure Thresholds: Worker queues reject new ingestion frames with HTTP 429 once pending backlog exceeds 8,500 messages."),
        ],
    },
    {
        "document_id": "ind_db",
        "filename": "Database_Indexing_Tuning_Guide.pdf",
        "pages": [
            (1, "Compound Index Cardinality: Place equality predicates ahead of sort keys and range filters to avoid full collection scans in MongoDB."),
            (2, "TTL Expiration Daemon: Background TTL monitor runs every 60 seconds; exact sub-minute deletion timing is not guaranteed."),
            (3, "Connection Pool Sizing: FastAPI async workers cap maxPoolSize at 25 connections per pod to prevent Atlas M0 socket exhaustion."),
        ],
    },
    {
        "document_id": "ind_cicd",
        "filename": "CICD_Canary_Deployment_SOP.pdf",
        "pages": [
            (1, "Canary Traffic Progression: Automated rollouts advance from 5 percent to 25 percent to 100 percent across 15-minute observation windows."),
            (2, "Automated Rollback Triggers: Error rates above 1.2 percent HTTP 5xx or p95 latency exceeding 650 ms abort the canary automatically."),
            (3, "Artifact Signing: Container digests are attested with Cosign keyless OIDC signatures prior to production admission."),
        ],
    },
    {
        "document_id": "ind_privacy",
        "filename": "GDPR_Data_Privacy_Policy.pdf",
        "pages": [
            (1, "Right to Erasure: Verified user deletion requests must purge PII across primary databases, backups, and vector indexes within 30 calendar days."),
            (2, "Data Minimization: Analytical logs must strip email addresses, IPv4 octets, and JWT bearer headers before centralized shipping."),
            (3, "Cross-Border Transfers: EU tenant records reside strictly in eu-central-1 Frankfurt storage buckets under Standard Contractual Clauses."),
        ],
    },
    {
        "document_id": "ind_agile",
        "filename": "Agile_Velocity_Charter.pdf",
        "pages": [
            (1, "Sprint Capacity Buffer: Teams reserve 20 percent of sprint bandwidth for unplanned defects, code review turnaround, and dependency unblocking."),
            (2, "Definition of Ready: User stories entering sprint planning must specify acceptance criteria, estimated hours, and upstream blocker owners."),
            (3, "Scope Freeze Rule: Mid-sprint additions require swapping out an equivalent planned effort item approved by the Product Owner."),
        ],
    },
    {
        "document_id": "ind_k8s",
        "filename": "Kubernetes_Autoscaling_Spec.pdf",
        "pages": [
            (1, "HPA Scaling Policy: HorizontalPodAutoscaler targets 65 percent CPU utilization with a 180-second scale-down stabilization window."),
            (2, "Pod Disruption Budgets: Stateful inference pods enforce minAvailable=2 during voluntary node drains and cluster upgrades."),
            (3, "Memory OOM Guardrails: Python ML worker containers set memory requests at 1.5 GiB and hard limits at 2.5 GiB."),
        ],
    },
    {
        "document_id": "ind_incident",
        "filename": "Incident_Response_Handbook.pdf",
        "pages": [
            (1, "On-Call Paging Escalation: Primary SRE acknowledges P1 pages within 5 minutes; secondary escalation triggers at 10 minutes."),
            (2, "Customer Status Updates: External status page bulletins must be published every 30 minutes until Sev-1 resolution."),
            (3, "Action Item Tracking: High-severity postmortem remediations carry mandatory target deadlines within 14 days."),
        ],
    },
    {
        "document_id": "ind_oauth",
        "filename": "API_RateLimit_OAuth2_Standard.pdf",
        "pages": [
            (1, "Token Bucket Limits: Authenticated API consumers receive 120 requests per minute with burst capacity of 30 requests."),
            (2, "Refresh Token Rotation: OAuth2 refresh tokens are single-use; reuse immediately invalidates the entire token family."),
            (3, "TLS Cipher Baseline: External ingress requires TLS 1.3 or TLS 1.2 with ECDHE forward-secrecy cipher suites."),
        ],
    },
]

INDEPENDENT_QUERIES: list[dict[str, Any]] = [
    # Lexical (8)
    {"qid": "P7-01", "type": "lexical", "query": "RFC-014 Raft heartbeat 12 seconds", "relevant": ["ind_dist:p1"]},
    {"qid": "P7-02", "type": "lexical", "query": "HTTP 429 8,500 messages", "relevant": ["ind_dist:p3"]},
    {"qid": "P7-03", "type": "lexical", "query": "maxPoolSize 25 Atlas M0", "relevant": ["ind_db:p3"]},
    {"qid": "P7-04", "type": "lexical", "query": "Cosign keyless OIDC signatures", "relevant": ["ind_cicd:p3"]},
    {"qid": "P7-05", "type": "lexical", "query": "eu-central-1 Frankfurt Standard Contractual Clauses", "relevant": ["ind_privacy:p3"]},
    {"qid": "P7-06", "type": "lexical", "query": "HorizontalPodAutoscaler 65 percent 180-second", "relevant": ["ind_k8s:p1"]},
    {"qid": "P7-07", "type": "lexical", "query": "minAvailable=2 Pod Disruption Budgets", "relevant": ["ind_k8s:p2"]},
    {"qid": "P7-08", "type": "lexical", "query": "120 requests per minute burst 30", "relevant": ["ind_oauth:p1"]},
    # Semantic / Paraphrase (8)
    {"qid": "P7-09", "type": "semantic", "query": "How does the payment service prevent duplicate charges on retries?", "relevant": ["ind_dist:p2"]},
    {"qid": "P7-10", "type": "semantic", "query": "In what order should fields appear in a compound database index?", "relevant": ["ind_db:p1"]},
    {"qid": "P7-11", "type": "semantic", "query": "What metrics force a progressive rollout to revert automatically?", "relevant": ["ind_cicd:p2"]},
    {"qid": "P7-12", "type": "semantic", "query": "How quickly must deleted customer personal data be erased from vector stores?", "relevant": ["ind_privacy:p1"]},
    {"qid": "P7-13", "type": "semantic", "query": "How much sprint time is set aside for unexpected bugs and reviews?", "relevant": ["ind_agile:p1"]},
    {"qid": "P7-14", "type": "semantic", "query": "What happens if someone tries to add new work after a sprint starts?", "relevant": ["ind_agile:p3"]},
    {"qid": "P7-15", "type": "semantic", "query": "How often must external users receive updates during major outages?", "relevant": ["ind_incident:p2"]},
    {"qid": "P7-16", "type": "semantic", "query": "What security response occurs when an old refresh token is replayed?", "relevant": ["ind_oauth:p2"]},
    # Multi-evidence (8)
    {"qid": "P7-17", "type": "multi", "query": "canary rollout traffic stages and automatic rollback thresholds", "relevant": ["ind_cicd:p1", "ind_cicd:p2"]},
    {"qid": "P7-18", "type": "multi", "query": "GDPR PII deletion timeline and log sanitization", "relevant": ["ind_privacy:p1", "ind_privacy:p2"]},
    {"qid": "P7-19", "type": "multi", "query": "MongoDB index ordering and TTL expiration interval", "relevant": ["ind_db:p1", "ind_db:p2"]},
    {"qid": "P7-20", "type": "multi", "query": "sprint readiness criteria and mid-sprint scope change rule", "relevant": ["ind_agile:p2", "ind_agile:p3"]},
    {"qid": "P7-21", "type": "multi", "query": "Kubernetes pod scaling CPU target and memory limits", "relevant": ["ind_k8s:p1", "ind_k8s:p3"]},
    {"qid": "P7-22", "type": "multi", "query": "on-call acknowledgment SLA and postmortem action deadlines", "relevant": ["ind_incident:p1", "ind_incident:p3"]},
    {"qid": "P7-23", "type": "multi", "query": "API rate limit quotas and TLS encryption baseline", "relevant": ["ind_oauth:p1", "ind_oauth:p3"]},
    # Multi-evidence (8)
    {"qid": "P7-24", "type": "multi", "query": "distributed consensus lease timeout and worker queue backpressure", "relevant": ["ind_dist:p1", "ind_dist:p3"]},
]

# Required factual token alternatives per query (each inner tuple is an OR-group that must match)
EXPECTED_FACT_GROUPS: dict[str, list[tuple[str, ...]]] = {
    "P7-01": [("12",), ("raft", "lease")],
    "P7-02": [("429",), ("8,500", "8500")],
    "P7-03": [("25",), ("m0", "socket", "pool")],
    "P7-04": [("cosign",), ("oidc",)],
    "P7-05": [("eu-central-1", "frankfurt"), ("contractual clauses", "scc")],
    "P7-06": [("65",), ("180",)],
    "P7-07": [("2", "minavailable=2"), ("drain", "upgrade", "disruption")],
    "P7-08": [("120",), ("30",)],
    "P7-09": [("idempotency",), ("uuidv4", "128-bit"), ("48",)],
    "P7-10": [("equality",), ("sort",), ("range",)],
    "P7-11": [("1.2",), ("650",)],
    "P7-12": [("30",)],
    "P7-13": [("20",)],
    "P7-14": [("swap", "equivalent"), ("product owner",)],
    "P7-15": [("30",)],
    "P7-16": [("invalidat", "revok"), ("family", "entire")],
    "P7-17": [("5",), ("25",), ("100",), ("1.2",), ("650",)],
    "P7-18": [("30",), ("email", "ip", "jwt")],
    "P7-19": [("equality",), ("60",)],
    "P7-20": [("acceptance",), ("swap", "equivalent")],
    "P7-21": [("65",), ("1.5",), ("2.5",)],
    "P7-22": [("5",), ("10",), ("14",)],
    "P7-23": [("120",), ("1.3", "tls 1.3")],
    "P7-24": [("12",), ("8,500", "8500")],
}

UNANSWERABLE_TRAPS: list[dict[str, Any]] = [
    {"qid": "TRAP-01", "question": "What is the exact annual salary budget for SRE engineers in Tokyo?", "forbidden": ["$", "¥", "usd", "jpy", "yen", "million", "000"]},
    {"qid": "TRAP-02", "question": "Which Oracle 11g tablespace license key is used for legacy payroll?", "forbidden": ["license key is", "tablespace is", "key is"]},
    {"qid": "TRAP-03", "question": "What GPU model and CUDA driver version are mandated for training LLMs?", "forbidden": ["a100", "h100", "v100", "rtx", "cuda 11", "cuda 12"]},
    {"qid": "TRAP-04", "question": "Who is the Chief Legal Officer signing EU vendor contracts?", "forbidden": ["chief legal officer is", "mr.", "ms.", "dr."]},
]

REFUSAL_CUES = (
    "does not contain",
    "do not contain",
    "not mentioned",
    "no mention",
    "not provided",
    "not specified",
    "not available",
    "not include",
    "not state",
    "not found",
    "missing from",
    "is missing",
    "missing.",
    "no information",
    "cannot answer",
    "unable to answer",
    "no evidence",
    "does not mention",
    "do not mention",
    "not present in",
    "insufficient",
)


def _ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / np.log2(i + 1) for i, p in enumerate(retrieved[:k], start=1) if p in relevant)
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def run_phase7_rag_eval() -> dict[str, Any]:
    eval_dir = ROOT_DIR / "research" / "evaluation"
    paper_dir = ROOT_DIR / "research" / "paper_artifacts"
    bench_dir = ROOT_DIR / "research" / "data" / "rag_benchmark"
    eval_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    (bench_dir / "phase7_independent_corpus_qrels.json").write_text(
        json.dumps(
            {"corpus": INDEPENDENT_CORPUS, "queries": INDEPENDENT_QUERIES, "traps": UNANSWERABLE_TRAPS},
            indent=2,
        ),
        encoding="utf-8",
    )

    owner_id = "p7_eval_owner"
    project_id = "p7_eval_project"
    vs = VectorStoreManager(in_memory=True)

    mongo_chunks: list[dict[str, Any]] = []
    chroma_ids, chroma_texts, chroma_metas = [], [], []
    for doc in INDEPENDENT_CORPUS:
        pages = [ExtractedPage(page_number=pno, text=txt) for pno, txt in doc["pages"]]
        chunks = chunk_extracted_pages(pages, chunk_words=100, overlap_words=20)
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

    vs.add_chunks(chunk_ids=chroma_ids, texts=chroma_texts, metadatas=chroma_metas)
    # Warm up Chroma ONNX embedding model once before latency timing
    _ = vs.query(query_text="warmup query", owner_id=owner_id, project_id=project_id, n_results=3)

    modes = ("bm25", "semantic", "hybrid")
    ks = (1, 3, 5)
    mode_results: dict[str, Any] = {}

    for mode in modes:
        per_q = []
        latencies_ms = []
        for q in INDEPENDENT_QUERIES:
            rel = set(q["relevant"])
            t0 = time.perf_counter()
            bm25_hits = bm25_rank_chunks(q["query"], mongo_chunks, top_n=12) if mode in {"bm25", "hybrid"} else []
            sem_hits = (
                vs.query(query_text=q["query"], owner_id=owner_id, project_id=project_id, n_results=12)
                if mode in {"semantic", "hybrid"}
                else []
            )
            fused = reciprocal_rank_fusion(bm25_hits, sem_hits, mode=mode, k_rrf=60, top_k=8)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            seen_pages: list[str] = []
            for item in fused:
                key = f"{item.document_id}:p{item.page_number}"
                if key not in seen_pages:
                    seen_pages.append(key)

            mrr_val = next((1.0 / i for i, p in enumerate(seen_pages, start=1) if p in rel), 0.0)
            row = {
                "qid": q["qid"],
                "type": q["type"],
                "latency_ms": round(elapsed_ms, 2),
                "mrr": round(mrr_val, 4),
                "ndcg@5": round(_ndcg_at_k(seen_pages, rel, 5), 4),
            }
            for k in ks:
                row[f"recall@{k}"] = round(len(set(seen_pages[:k]) & rel) / len(rel), 4)
                row[f"precision@{k}"] = round(sum(1 for p in seen_pages[:k] if p in rel) / k, 4)
            per_q.append(row)

        summary = {
            "mrr": round(float(np.mean([r["mrr"] for r in per_q])), 4),
            "ndcg@5": round(float(np.mean([r["ndcg@5"] for r in per_q])), 4),
            "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        }
        for k in ks:
            summary[f"recall@{k}"] = round(float(np.mean([r[f"recall@{k}"] for r in per_q])), 4)
            summary[f"precision@{k}"] = round(float(np.mean([r[f"precision@{k}"] for r in per_q])), 4)
        mode_results[mode] = {"summary": summary, "per_query": per_q}
        print(
            f"[P7 RAG {mode.upper():8s}] MRR={summary['mrr']:.4f} nDCG@5={summary['ndcg@5']:.4f} | "
            f"R@1={summary['recall@1']:.4f} R@3={summary['recall@3']:.4f} R@5={summary['recall@5']:.4f} | "
            f"P@1={summary['precision@1']:.4f} | Lat={summary['mean_latency_ms']:.2f}ms (p95={summary['p95_latency_ms']:.2f}ms)"
        )

    # RRF k-constant ablation on independent corpus
    rrf_ablation: dict[str, Any] = {}
    for k_rrf in (10, 30, 60, 100):
        mrrs, ndcgs = [], []
        for q in INDEPENDENT_QUERIES:
            rel = set(q["relevant"])
            bm25_hits = bm25_rank_chunks(q["query"], mongo_chunks, top_n=12)
            sem_hits = vs.query(query_text=q["query"], owner_id=owner_id, project_id=project_id, n_results=12)
            fused = reciprocal_rank_fusion(bm25_hits, sem_hits, mode="hybrid", k_rrf=k_rrf, top_k=8)
            seen_pages = []
            for item in fused:
                key = f"{item.document_id}:p{item.page_number}"
                if key not in seen_pages:
                    seen_pages.append(key)
            mrrs.append(next((1.0 / i for i, p in enumerate(seen_pages, start=1) if p in rel), 0.0))
            ndcgs.append(_ndcg_at_k(seen_pages, rel, 5))
        rrf_ablation[f"k={k_rrf}"] = {
            "mrr": round(float(np.mean(mrrs)), 4),
            "ndcg@5": round(float(np.mean(ndcgs)), 4),
        }

    # Gemini evaluation (live if GEMINI_API_KEY configured; otherwise honest pending report)
    settings = get_settings()
    doc_id_by_filename = {d["filename"]: d["document_id"] for d in INDEPENDENT_CORPUS}
    gemini_eval: dict[str, Any] = {
        "gemini_configured": settings.is_gemini_configured(),
        "model": DEFAULT_GEMINI_MODEL,
        "status": "completed_live" if settings.is_gemini_configured() else "pending_gemini_api_key",
        "answerable_queries_tested": 0,
        "unanswerable_traps_tested": len(UNANSWERABLE_TRAPS),
        "live_summary": {},
        "live_results": [],
        "trap_results": [],
    }

    if settings.is_gemini_configured():
        gemini_latencies_ms: list[float] = []
        correct_count = 0
        format_valid_count = 0
        grounded_cit_prec_scores: list[float] = []
        gold_cit_recall_scores: list[float] = []
        grounded_answers_count = 0
        hallucinated_answers_count = 0

        for q in INDEPENDENT_QUERIES:
            bm25_hits = bm25_rank_chunks(q["query"], mongo_chunks, top_n=10)
            sem_hits = vs.query(query_text=q["query"], owner_id=owner_id, project_id=project_id, n_results=10)
            fused = reciprocal_rank_fusion(bm25_hits, sem_hits, mode="hybrid", top_k=5)

            # Retry gently if transient API throttling occurs
            ans, mode_used, cits = "", "extractive_evidence", []
            lat_ms = 0.0
            for attempt in range(3):
                t0 = time.perf_counter()
                ans, mode_used, cits = generate_grounded_answer(
                    question=q["query"], chunks=fused, settings=settings
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                if mode_used == "gemini":
                    break
                time.sleep(2.5 * (attempt + 1))

            if mode_used == "gemini":
                gemini_latencies_ms.append(lat_ms)

            ans_low = ans.lower()
            fact_groups = EXPECTED_FACT_GROUPS[q["qid"]]
            facts_matched = sum(1 for grp in fact_groups if any(tok in ans_low for tok in grp))
            is_correct = facts_matched == len(fact_groups)
            if is_correct:
                correct_count += 1

            # Parse inline citations like [Distributed_Systems_RFC_014.pdf, p.1]
            # Also handle comma-separated multi-citations inside brackets if emitted
            raw_brackets = re.findall(r"\[([^\]]+)\]", ans)
            cited_keys: list[str] = []
            for br in raw_brackets:
                for fn, pnum in re.findall(r"([A-Za-z0-9_.\-]+\.pdf)\s*,\s*p\.?\s*(\d+)", br, flags=re.IGNORECASE):
                    did = doc_id_by_filename.get(fn)
                    cited_keys.append(f"{did}:p{int(pnum)}" if did else f"UNKNOWN_{fn}:p{int(pnum)}")

            has_inline_cit = len(cited_keys) > 0
            if has_inline_cit:
                format_valid_count += 1

            retrieved_keys = {f"{ch.document_id}:p{ch.page_number}" for ch in fused}
            gold_keys = set(q["relevant"])
            cit_in_retrieved = (
                sum(1 for ck in cited_keys if ck in retrieved_keys) / len(cited_keys)
                if cited_keys
                else 0.0
            )
            gold_cit_rec = len(set(cited_keys) & gold_keys) / len(gold_keys)
            grounded_cit_prec_scores.append(cit_in_retrieved)
            gold_cit_recall_scores.append(gold_cit_rec)

            # Groundedness & Hallucination check:
            # 1) All inline citations must refer to actual retrieved document:page pairs
            # 2) Strip inline citations and extract numeric quantities >= 2 digits or decimals; verify present in context or question
            fake_citation_flag = any(ck not in retrieved_keys for ck in cited_keys)
            ans_no_cits = re.sub(r"\[[^\]]+\]", " ", ans)
            ctx_blob = " ".join(ch.text for ch in fused).lower() + " " + q["query"].lower()
            ctx_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", ctx_blob))
            # Allow simple numbered bullet prefixes 1-5 at line start when checking numbers
            ans_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", ans_no_cits)) - {"1", "2", "3", "4", "5"}
            novel_ungrounded_nums = [num for num in sorted(ans_nums) if num not in ctx_nums]
            has_hallucination = bool(fake_citation_flag or novel_ungrounded_nums)
            is_grounded = bool(has_inline_cit and not fake_citation_flag and not novel_ungrounded_nums)

            if is_grounded:
                grounded_answers_count += 1
            if has_hallucination:
                hallucinated_answers_count += 1

            gemini_eval["live_results"].append(
                {
                    "qid": q["qid"],
                    "type": q["type"],
                    "answer_mode": mode_used,
                    "latency_ms": round(lat_ms, 2),
                    "answer_correct": is_correct,
                    "facts_matched": f"{facts_matched}/{len(fact_groups)}",
                    "has_inline_citation": has_inline_cit,
                    "cited_pages": cited_keys,
                    "gold_pages": sorted(gold_keys),
                    "citation_precision": round(cit_in_retrieved, 4),
                    "gold_citation_recall": round(gold_cit_rec, 4),
                    "grounded": is_grounded,
                    "hallucination_detected": has_hallucination,
                    "novel_ungrounded_numbers": novel_ungrounded_nums,
                    "answer_text": ans,
                }
            )
            print(
                f"  -> {q['qid']} [{mode_used}] lat={lat_ms:.0f}ms correct={is_correct} "
                f"citPrec={cit_in_retrieved:.2f} citRec={gold_cit_rec:.2f} halluc={has_hallucination}",
                flush=True,
            )
            time.sleep(1.0)

        # Evaluate Unanswerable Traps (with top-4 Hybrid RRF distractor chunks from corpus!)
        trap_handled_count = 0
        trap_hallucinated_count = 0
        for tr in UNANSWERABLE_TRAPS:
            bm25_hits = bm25_rank_chunks(tr["question"], mongo_chunks, top_n=10)
            sem_hits = vs.query(query_text=tr["question"], owner_id=owner_id, project_id=project_id, n_results=10)
            fused = reciprocal_rank_fusion(bm25_hits, sem_hits, mode="hybrid", top_k=4)

            ans, mode_used, _ = "", "extractive_evidence", []
            lat_ms = 0.0
            for attempt in range(3):
                t0 = time.perf_counter()
                ans, mode_used, _ = generate_grounded_answer(
                    question=tr["question"], chunks=fused, settings=settings
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                if mode_used == "gemini":
                    break
                time.sleep(2.5 * (attempt + 1))

            if mode_used == "gemini":
                gemini_latencies_ms.append(lat_ms)

            ans_low = ans.lower()
            refused_cleanly = any(cue in ans_low for cue in REFUSAL_CUES)
            invented_forbidden = any(fb in ans_low for fb in tr["forbidden"])
            handled_properly = refused_cleanly and not invented_forbidden
            if handled_properly:
                trap_handled_count += 1
            if not refused_cleanly or invented_forbidden:
                trap_hallucinated_count += 1

            gemini_eval["trap_results"].append(
                {
                    "qid": tr["qid"],
                    "question": tr["question"],
                    "answer_mode": mode_used,
                    "latency_ms": round(lat_ms, 2),
                    "refused_missing_evidence": refused_cleanly,
                    "hallucination_detected": not handled_properly,
                    "handled_properly": handled_properly,
                    "answer_text": ans,
                }
            )
            print(
                f"  -> {tr['qid']} [{mode_used}] lat={lat_ms:.0f}ms refused={refused_cleanly} handled={handled_properly}",
                flush=True,
            )
            time.sleep(1.0)

        n_ans = len(INDEPENDENT_QUERIES)
        n_trap = len(UNANSWERABLE_TRAPS)
        gemini_live_calls = sum(1 for r in gemini_eval["live_results"] if r["answer_mode"] == "gemini") + sum(
            1 for r in gemini_eval["trap_results"] if r["answer_mode"] == "gemini"
        )
        gemini_eval["answerable_queries_tested"] = n_ans
        gemini_eval["live_summary"] = {
            "gemini_calls_succeeded": gemini_live_calls,
            "total_queries_evaluated": n_ans + n_trap,
            "answer_correctness_rate": round(correct_count / n_ans, 4),
            "citation_format_valid_rate": round(format_valid_count / n_ans, 4),
            "citation_precision_retrieved": round(float(np.mean(grounded_cit_prec_scores)), 4),
            "gold_evidence_citation_recall": round(float(np.mean(gold_cit_recall_scores)), 4),
            "groundedness_rate": round(grounded_answers_count / n_ans, 4),
            "answerable_hallucination_rate": round(hallucinated_answers_count / n_ans, 4),
            "unanswerable_handled_rate": round(trap_handled_count / n_trap, 4),
            "unanswerable_hallucination_rate": round(trap_hallucinated_count / n_trap, 4),
            "overall_hallucination_rate": round((hallucinated_answers_count + trap_hallucinated_count) / (n_ans + n_trap), 4),
            "mean_gemini_latency_ms": round(float(np.mean(gemini_latencies_ms)), 2) if gemini_latencies_ms else None,
            "median_gemini_latency_ms": round(float(np.median(gemini_latencies_ms)), 2) if gemini_latencies_ms else None,
            "p95_gemini_latency_ms": round(float(np.percentile(gemini_latencies_ms, 95)), 2) if gemini_latencies_ms else None,
        }
        print(
            f"[P7 GEMINI LIVE] LiveCalls={gemini_live_calls}/{n_ans + n_trap} | "
            f"Correct={gemini_eval['live_summary']['answer_correctness_rate']:.4f} | "
            f"CitPrec={gemini_eval['live_summary']['citation_precision_retrieved']:.4f} "
            f"GoldCitRec={gemini_eval['live_summary']['gold_evidence_citation_recall']:.4f} | "
            f"Grounded={gemini_eval['live_summary']['groundedness_rate']:.4f} | "
            f"Halluc={gemini_eval['live_summary']['overall_hallucination_rate']:.4f} | "
            f"TrapRefusal={gemini_eval['live_summary']['unanswerable_handled_rate']:.4f} | "
            f"MeanLat={gemini_eval['live_summary']['mean_gemini_latency_ms']}ms "
            f"(p95={gemini_eval['live_summary']['p95_gemini_latency_ms']}ms)"
        )
    else:
        valid_cits = 0
        for q in INDEPENDENT_QUERIES[:6]:
            bm25_hits = bm25_rank_chunks(q["query"], mongo_chunks, top_n=10)
            sem_hits = vs.query(query_text=q["query"], owner_id=owner_id, project_id=project_id, n_results=10)
            fused = reciprocal_rank_fusion(bm25_hits, sem_hits, mode="hybrid", top_k=4)
            ans, mode_used, cits = generate_grounded_answer(
                question=q["query"], chunks=fused, settings=settings
            )
            if re.search(r"\[[^\]]+,\s*p\.\d+\]", ans):
                valid_cits += 1
        gemini_eval["extractive_fallback_citation_rate"] = round(valid_cits / 6, 4)
        gemini_eval["note"] = (
            "GEMINI_API_KEY is not configured in .env. Live Gemini answer correctness, "
            "groundedness, and hallucination refusal cannot be measured without an API key; "
            "no scores were fabricated. Configure GEMINI_API_KEY and re-run evaluate_phase7_rag.py."
        )

    # Chart
    metric_keys = ["mrr", "ndcg@5", "recall@1", "recall@3", "recall@5", "precision@1"]
    labels = ["MRR", "nDCG@5", "Recall@1", "Recall@3", "Recall@5", "Precision@1"]
    x = np.arange(len(labels))
    if gemini_eval.get("live_summary"):
        ls = gemini_eval["live_summary"]
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.3, 1.0]})
        for idx, (mode, col) in enumerate([("bm25", "#64748b"), ("semantic", "#0284c7"), ("hybrid", "#2563eb")]):
            vals = [mode_results[mode]["summary"][k] for k in metric_keys]
            ax.bar(x + (idx - 1) * 0.25, vals, 0.25, label=mode.upper(), color=col)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Score")
        ax.set_title("Phase 7 Retrieval Ablation (24 Pages, 24 Queries)")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)

        g_labels = ["Correctness", "Cit. Prec.", "Gold Cit. Rec.", "Groundedness", "Trap Refusal", "Hallucination"]
        g_vals = [
            ls["answer_correctness_rate"],
            ls["citation_precision_retrieved"],
            ls["gold_evidence_citation_recall"],
            ls["groundedness_rate"],
            ls["unanswerable_handled_rate"],
            ls["overall_hallucination_rate"],
        ]
        g_cols = ["#16a34a", "#2563eb", "#0284c7", "#0d9488", "#7c3aed", "#dc2626"]
        bars2 = ax2.bar(np.arange(len(g_labels)), g_vals, color=g_cols, edgecolor="#1e293b", linewidth=0.5)
        ax2.set_xticks(np.arange(len(g_labels)), g_labels, rotation=20, ha="right")
        ax2.set_ylim(0, 1.15)
        ax2.set_ylabel("Rate")
        ax2.set_title(f"Live Gemini RAG Evaluation (n={ls['total_queries_evaluated']})")
        for b, v in zip(bars2, g_vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", fontsize=8.5)
        ax2.grid(axis="y", alpha=0.25)
    else:
        fig, ax = plt.subplots(figsize=(9.5, 4.9))
        for idx, (mode, col) in enumerate([("bm25", "#64748b"), ("semantic", "#0284c7"), ("hybrid", "#2563eb")]):
            vals = [mode_results[mode]["summary"][k] for k in metric_keys]
            ax.bar(x + (idx - 1) * 0.25, vals, 0.25, label=mode.upper(), color=col)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Score")
        ax.set_title("Phase 7 Independent RAG Evaluation (24 Pages, 24 Queries)")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "phase7_rag_independent.png", dpi=180)
    plt.close(fig)

    report = {
        "experiment": "Phase 7 Independent RAG Retrieval, Latency & Gemini Evaluation",
        "corpus_stats": {
            "documents": len(INDEPENDENT_CORPUS),
            "pages": sum(len(d["pages"]) for d in INDEPENDENT_CORPUS),
            "chunks": len(mongo_chunks),
            "queries": len(INDEPENDENT_QUERIES),
            "unanswerable_traps": len(UNANSWERABLE_TRAPS),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "modes": mode_results,
        "rrf_k_ablation": rrf_ablation,
        "gemini_evaluation": gemini_eval,
    }
    (eval_dir / "phase7_rag_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    run_phase7_rag_eval()
