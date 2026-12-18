"""Tests for Phase 6 Advanced Analytics, Gantt timeline, PDF/CSV exports, and Copilot SHAP/Gemini."""

from datetime import date, timedelta
import io
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.core.config import Settings, get_settings
from app.rag.vector_store import VectorStoreManager, get_vector_store
from tests.test_documents_rag_chat import _make_two_page_pdf_bytes


def _register_and_headers(client: TestClient, name: str, email: str) -> dict[str, str]:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": name, "email": email, "password": "StrongPassword123"},
    )
    assert res.status_code == 201, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_analytics_overview_gantt_and_pdf_csv_reports(client: TestClient) -> None:
    mem_vs = VectorStoreManager(in_memory=True)
    client.app.dependency_overrides[get_vector_store] = lambda: mem_vs

    headers_a = _register_and_headers(client, "Analytics Owner", "ana@example.com")
    headers_b = _register_and_headers(client, "Other User", "otherana@example.com")

    pid = client.post(
        "/api/v1/projects",
        headers=headers_a,
        json={"name": "Phase 6 Analytics Project", "status": "active"},
    ).json()["id"]

    yesterday = (date.today() - timedelta(days=2)).isoformat()
    next_week = (date.today() + timedelta(days=6)).isoformat()

    client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={
            "project_id": pid,
            "task_code": "G-1",
            "title": "Overdue Critical Migration",
            "priority": "critical",
            "status": "in_progress",
            "assignee": "Alice",
            "start_date": (date.today() - timedelta(days=7)).isoformat(),
            "deadline": yesterday,
            "planned_hours": 24.0,
            "progress": 50,
            "dependencies": ["G-0"],
        },
    )
    client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={
            "project_id": pid,
            "task_code": "G-2",
            "title": "Documentation Sign-Off",
            "priority": "low",
            "status": "completed",
            "assignee": "Bob",
            "deadline": next_week,
            "planned_hours": 6.0,
            "progress": 100,
        },
    )

    # Overview & Gantt
    ov = client.get(f"/api/v1/analytics/overview?project_id={pid}", headers=headers_a)
    assert ov.status_code == 200, ov.text
    ov_data = ov.json()
    assert ov_data["kpis"]["total_tasks"] == 2
    assert ov_data["kpis"]["overdue_tasks"] == 1
    assert len(ov_data["workload_by_assignee"]) == 2
    assert len(ov_data["gantt_timeline"]) == 2
    assert sum(r["count"] for r in ov_data["risk_distribution"]) == 2
    assert "Effort Overrun" in ov_data["model_limitations"]["prediction_target"]

    # CSV Report Export
    csv_res = client.get(f"/api/v1/reports/export/csv?project_id={pid}", headers=headers_a)
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]
    assert "Overdue Critical Migration" in csv_res.text
    assert "effort_overrun_probability" in csv_res.text

    # PDF Report Export (parse with pypdf to confirm valid multi-section PDF)
    pdf_res = client.get(f"/api/v1/reports/export/pdf?project_id={pid}", headers=headers_a)
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-")
    reader = PdfReader(io.BytesIO(pdf_res.content))
    extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "Phase 6 Analytics Project" in extracted
    assert "Methodological Notice" in extracted

    # Cross-user authorization check
    assert client.get(f"/api/v1/analytics/overview?project_id={pid}", headers=headers_b).status_code == 403
    assert client.get(f"/api/v1/reports/export/pdf?project_id={pid}", headers=headers_b).status_code == 403


def test_copilot_shap_recommendations_rag_benchmark_and_gemini_paths(client: TestClient) -> None:
    mem_vs = VectorStoreManager(in_memory=True)
    client.app.dependency_overrides[get_vector_store] = lambda: mem_vs

    headers = _register_and_headers(client, "Copilot Lead", "copilot@example.com")
    pid = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Copilot Integration Project"},
    ).json()["id"]

    client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "project_id": pid,
            "title": "Investigate intermittent race condition",
            "description": "Legacy distributed queue concurrency bug?",
            "priority": "critical",
            "deadline": (date.today() - timedelta(days=1)).isoformat(),
            "planned_hours": 28.0,
            "dependencies": ["DEP-1"],
        },
    )

    client.post(
        f"/api/v1/documents/upload?project_id={pid}",
        headers=headers,
        files={"file": ("phoenix_charter.pdf", _make_two_page_pdf_bytes(), "application/pdf")},
    )

    # Neutral RAG benchmark endpoint
    rb = client.get("/api/v1/rag/benchmark", headers=headers)
    assert rb.status_code == 200
    assert "expanded" in rb.json()
    assert set(rb.json()["expanded"]["modes"].keys()) == {"bm25", "semantic", "hybrid"}

    # Copilot response without GEMINI_API_KEY includes SHAP highlights, recommendations, and citations
    chat = client.post(
        "/api/v1/chat/ask",
        headers=headers,
        json={"message": "What risks, SHAP drivers, and PDF mitigation rules apply?", "project_id": pid},
    )
    assert chat.status_code == 200, chat.text
    c_data = chat.json()
    assert c_data["answer_mode"] == "extractive_evidence"
    assert len(c_data["shap_highlights"]) == 1
    assert len(c_data["recommendations"]) >= 1
    assert len(c_data["citations"]) >= 1

    # Verify Gemini status & mocked live Gemini synthesis path when key is configured
    g_status = client.get("/api/v1/chat/gemini-status", headers=headers)
    assert g_status.status_code == 200
    assert g_status.json()["configured"] is False

    g_verify_unconf = client.post("/api/v1/chat/verify-gemini", headers=headers)
    assert g_verify_unconf.status_code == 200
    assert g_verify_unconf.json()["verified"] is False

    # Override settings temporarily with a mock key and mock google.genai.Client
    configured_settings = Settings(
        _env_file=None,
        MONGODB_URI="",
        GEMINI_API_KEY="AIzaSyDummyTestKeyForMocking",
        JWT_SECRET_KEY="test-secret-key-for-unit-tests-at-least-32-chars",
        ENVIRONMENT="test",
    )
    client.app.dependency_overrides[get_settings] = lambda: configured_settings

    mock_resp = MagicMock()
    mock_resp.text = "Grounded synthesis citing [phoenix_charter.pdf, p.2] and SHAP drivers."
    mock_client_instance = MagicMock()
    mock_client_instance.models.generate_content.return_value = mock_resp

    with patch("app.rag.qa_service.genai.Client", return_value=mock_client_instance), patch(
        "app.chat.router.genai.Client", return_value=mock_client_instance
    ):
        v_ok = client.post("/api/v1/chat/verify-gemini", headers=headers)
        assert v_ok.status_code == 200
        assert v_ok.json()["verified"] is True

        chat_gem = client.post(
            "/api/v1/chat/ask",
            headers=headers,
            json={"message": "Summarize risks with citations.", "project_id": pid},
        )
        assert chat_gem.status_code == 200
        assert chat_gem.json()["answer_mode"] == "gemini"
        assert "phoenix_charter.pdf, p.2" in chat_gem.json()["answer"]
