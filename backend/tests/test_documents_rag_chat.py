"""Tests for Phase 5 PDF ingestion, Hybrid RAG (BM25 + ChromaDB + RRF), and Copilot chat."""

import io
from datetime import date, timedelta

from fastapi.testclient import TestClient
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

from app.rag.vector_store import VectorStoreManager, get_vector_store


def _make_two_page_pdf_bytes() -> bytes:
    """Create a valid 2-page PDF in memory with extractable text for RAG tests."""
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig1 = plt.figure(figsize=(8.5, 11))
        fig1.text(
            0.1,
            0.8,
            "Project Phoenix Charter: Executive sponsor is Dr. Rao.\n"
            "Contingency budget reserve is 250000 USD under ISO-27001 compliance.\n"
            "Critical deliverable D-101 covers cloud database migration.",
            fontsize=11,
        )
        pdf.savefig(fig1)
        plt.close(fig1)

        fig2 = plt.figure(figsize=(8.5, 11))
        fig2.text(
            0.1,
            0.8,
            "Risk Mitigation Playbook Page Two: Upstream vendor API delays must be\n"
            "isolated using contract mock stubs and weekly milestone gate reviews.\n"
            "Overdue tasks trigger immediate scope triage.",
            fontsize=11,
        )
        pdf.savefig(fig2)
        plt.close(fig2)
    return buf.getvalue()


def _register_and_headers(client: TestClient, name: str, email: str) -> dict[str, str]:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": name, "email": email, "password": "StrongPassword123"},
    )
    assert res.status_code == 201, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_pdf_upload_validation_chunking_isolation_and_delete(client: TestClient) -> None:
    mem_vs = VectorStoreManager(in_memory=True)
    client.app.dependency_overrides[get_vector_store] = lambda: mem_vs

    headers_a = _register_and_headers(client, "Doc Owner A", "doca@example.com")
    headers_b = _register_and_headers(client, "Doc Owner B", "docb@example.com")

    pid_a = client.post(
        "/api/v1/projects",
        headers=headers_a,
        json={"name": "Phoenix Migration"},
    ).json()["id"]

    # Reject non-PDF and invalid PDF header
    bad_ext = client.post(
        f"/api/v1/documents/upload?project_id={pid_a}",
        headers=headers_a,
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 422

    bad_magic = client.post(
        f"/api/v1/documents/upload?project_id={pid_a}",
        headers=headers_a,
        files={"file": ("fake.pdf", b"NOT_A_PDF", "application/pdf")},
    )
    assert bad_magic.status_code == 422

    pdf_bytes = _make_two_page_pdf_bytes()
    up = client.post(
        f"/api/v1/documents/upload?project_id={pid_a}",
        headers=headers_a,
        files={"file": ("phoenix_charter.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201, up.text
    doc = up.json()
    doc_id = doc["id"]
    assert doc["page_count"] == 2
    assert doc["chunk_count"] >= 2

    # Inspect chunk metadata
    detail = client.get(f"/api/v1/documents/{doc_id}", headers=headers_a)
    assert detail.status_code == 200
    assert detail.json()["chunks_preview"][0]["page_number"] == 1

    # User B cannot list, inspect, or delete User A's document
    assert client.get("/api/v1/documents", headers=headers_b).json() == []
    assert client.get(f"/api/v1/documents/{doc_id}", headers=headers_b).status_code == 403
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=headers_b).status_code == 403

    # User B's RAG search cannot leak User A's chunks
    b_search = client.post(
        "/api/v1/rag/search",
        headers=headers_b,
        json={"query": "ISO-27001 contingency budget", "mode": "hybrid", "top_k": 5},
    )
    assert b_search.status_code == 200
    assert b_search.json()["results"] == []

    # Delete document removes MongoDB chunks and ChromaDB vectors
    del_res = client.delete(f"/api/v1/documents/{doc_id}", headers=headers_a)
    assert del_res.status_code == 200
    assert del_res.json()["deleted_chunks_count"] >= 2
    after_del = client.post(
        "/api/v1/rag/search",
        headers=headers_a,
        json={"query": "ISO-27001", "mode": "hybrid", "top_k": 5},
    )
    assert after_del.json()["results"] == []


def test_hybrid_rag_citations_project_scoping_insights_and_chat(client: TestClient) -> None:
    mem_vs = VectorStoreManager(in_memory=True)
    client.app.dependency_overrides[get_vector_store] = lambda: mem_vs

    headers = _register_and_headers(client, "RAG Lead", "raglead@example.com")
    p1 = client.post("/api/v1/projects", headers=headers, json={"name": "Project One"}).json()["id"]
    p2 = client.post("/api/v1/projects", headers=headers, json={"name": "Project Two"}).json()["id"]

    # Add an overdue task to Project One
    yesterday = (date.today() - timedelta(days=2)).isoformat()
    client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "project_id": p1,
            "title": "Vendor API Schema Freeze",
            "priority": "critical",
            "deadline": yesterday,
            "planned_hours": 24.0,
            "dependencies": ["UPSTREAM-1"],
        },
    )

    pdf_bytes = _make_two_page_pdf_bytes()
    client.post(
        f"/api/v1/documents/upload?project_id={p1}",
        headers=headers,
        files={"file": ("phoenix_charter.pdf", pdf_bytes, "application/pdf")},
    )

    # Compare bm25, semantic, and hybrid modes on Project One
    for mode in ("bm25", "semantic", "hybrid"):
        sr = client.post(
            "/api/v1/rag/search",
            headers=headers,
            json={
                "query": "mock contract stubs upstream vendor API delays",
                "project_id": p1,
                "mode": mode,
                "top_k": 3,
            },
        )
        assert sr.status_code == 200, sr.text
        hits = sr.json()["results"]
        assert len(hits) >= 1
        assert hits[0]["filename"] == "phoenix_charter.pdf"

    # Project Two scoping must NOT return Project One's document
    p2_search = client.post(
        "/api/v1/rag/search",
        headers=headers,
        json={"query": "ISO-27001 contingency", "project_id": p2, "mode": "hybrid", "top_k": 3},
    )
    assert p2_search.status_code == 200
    assert p2_search.json()["results"] == []

    # Grounded Q&A with page-level citations (graceful extractive fallback when GEMINI_API_KEY is unset)
    ask = client.post(
        "/api/v1/rag/ask",
        headers=headers,
        json={
            "question": "Who is the executive sponsor and what is the contingency budget?",
            "project_id": p1,
            "mode": "hybrid",
            "top_k": 3,
        },
    )
    assert ask.status_code == 200, ask.text
    ask_data = ask.json()
    assert len(ask_data["citations"]) >= 1
    assert ask_data["citations"][0]["filename"] == "phoenix_charter.pdf"
    assert "phoenix_charter.pdf, p." in ask_data["answer"]

    # Evidence-based project insights
    ins = client.get(f"/api/v1/rag/projects/{p1}/insights", headers=headers)
    assert ins.status_code == 200, ins.text
    ins_data = ins.json()
    assert ins_data["ml_risk_summary"]["overdue_tasks"] == 1
    assert len(ins_data["insights"]) >= 2

    # Integrated Copilot chat + persisted history
    chat_res = client.post(
        "/api/v1/chat/ask",
        headers=headers,
        json={
            "message": "Summarize overdue tasks, ML risk, and document mitigation rules.",
            "project_id": p1,
            "retrieval_mode": "hybrid",
        },
    )
    assert chat_res.status_code == 200, chat_res.text
    c_data = chat_res.json()
    assert c_data["dashboard_snapshot"]["overdue_tasks"] == 1
    assert c_data["ml_snapshot"] is not None
    assert len(c_data["citations"]) >= 1

    hist = client.get(f"/api/v1/chat/history?project_id={p1}", headers=headers)
    assert hist.status_code == 200
    assert len(hist.json()) == 1
