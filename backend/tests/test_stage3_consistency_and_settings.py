"""Stage 3 regression tests: analytics open-task consistency, clean AI prompts, and functional Settings auth APIs."""

from datetime import date, timedelta
import io
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.core.config import Settings, get_settings
from app.rag.vector_store import VectorStoreManager, get_vector_store
from tests.test_documents_rag_chat import _make_two_page_pdf_bytes


def _register(client: TestClient, name: str, email: str, password: str = "StrongPassword123") -> tuple[str, dict[str, str]]:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": name, "email": email, "password": password},
    )
    assert res.status_code == 201, res.text
    token = res.json()["access_token"]
    return token, {"Authorization": f"Bearer {token}"}


def test_analytics_open_vs_completed_consistency_across_endpoints(client: TestClient) -> None:
    mem_vs = VectorStoreManager(in_memory=True)
    client.app.dependency_overrides[get_vector_store] = lambda: mem_vs

    _, headers = _register(client, "Consistency Lead", "consist@example.com")
    pid = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Consistency Scope Project", "status": "active"},
    ).json()["id"]

    next_week = (date.today() + timedelta(days=5)).isoformat()
    # Create 14 open tasks + 1 completed task (15 total)
    for idx in range(14):
        resp = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "project_id": pid,
                "task_code": f"OPEN-{idx + 1}",
                "title": f"Open Task {idx + 1}",
                "priority": "high",
                "status": "in_progress",
                "assignee": "Alice",
                "deadline": next_week,
                "planned_hours": 16.0,
                "progress": 30,
            },
        )
        assert resp.status_code == 201, resp.text

    done_resp = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "project_id": pid,
            "task_code": "DONE-15",
            "title": "Completed Closed Milestone",
            "priority": "low",
            "status": "completed",
            "assignee": "Bob",
            "deadline": next_week,
            "planned_hours": 4.0,
            "progress": 100,
        },
    )
    assert done_resp.status_code == 201, done_resp.text

    dash = client.get(f"/api/v1/dashboard/summary?project_id={pid}", headers=headers)
    assert dash.status_code == 200
    assert dash.json()["kpis"]["total_tasks"] == 15
    assert dash.json()["kpis"]["open_tasks"] == 14
    assert dash.json()["kpis"]["completed_tasks"] == 1

    risk = client.get(f"/api/v1/ml/projects/{pid}/risk", headers=headers)
    assert risk.status_code == 200
    assert risk.json()["total_tasks"] == 15
    assert risk.json()["open_tasks"] == 14

    ov = client.get(f"/api/v1/analytics/overview?project_id={pid}", headers=headers)
    assert ov.status_code == 200
    ov_data = ov.json()
    assert ov_data["kpis"]["total_tasks"] == 15
    assert ov_data["kpis"]["open_tasks"] == 14
    assert sum(item["count"] for item in ov_data["risk_distribution"]) == 15
    assert sum(item["count"] for item in ov_data["open_risk_distribution"]) == 14

    csv_res = client.get(f"/api/v1/reports/export/csv?project_id={pid}", headers=headers)
    assert csv_res.status_code == 200
    assert "task_scope" in csv_res.text.splitlines()[0]
    assert ",completed," in csv_res.text
    assert ",open," in csv_res.text

    pdf_res = client.get(f"/api/v1/reports/export/pdf?project_id={pid}", headers=headers)
    assert pdf_res.status_code == 200
    extracted = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(pdf_res.content)).pages)
    assert "Open Tasks: 14" in extracted
    assert "Excludes 1 completed task(s)" in extracted
    assert "Completed Closed Milestone" not in extracted


def test_ai_prompts_fallback_and_rationales_avoid_internal_jargon(client: TestClient) -> None:
    mem_vs = VectorStoreManager(in_memory=True)
    client.app.dependency_overrides[get_vector_store] = lambda: mem_vs

    _, headers = _register(client, "AI Auditor", "aiaudit@example.com")
    pid = client.post("/api/v1/projects", headers=headers, json={"name": "Clean Language Project"}).json()["id"]
    client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "project_id": pid,
            "title": "Complex core database refactor",
            "priority": "critical",
            "deadline": (date.today() - timedelta(days=1)).isoformat(),
            "planned_hours": 32.0,
            "dependencies": ["D-1", "D-2"],
        },
    )
    client.post(
        f"/api/v1/documents/upload?project_id={pid}",
        headers=headers,
        files={"file": ("charter.pdf", _make_two_page_pdf_bytes(), "application/pdf")},
    )

    # Check What-If recommendations avoid log-odds / SHAP wording
    wi = client.post(
        "/api/v1/ml/predict-what-if",
        headers=headers,
        json={
            "title": "Large backend migration",
            "description": "",
            "planned_hours": 32.0,
            "priority": "high",
            "dependency_count": 2,
            "has_assignee": False,
        },
    )
    assert wi.status_code == 200
    for rec in wi.json()["recommendations"]:
        joined = f"{rec['title']} {rec['action']} {rec['rationale']}".lower()
        assert "log-odds" not in joined
        assert "shap" not in joined

    # Check extractive Copilot response avoids internal model/env jargon
    ext = client.post(
        "/api/v1/chat/ask",
        headers=headers,
        json={"message": "Summarize live tasks and charter constraints", "project_id": pid},
    )
    assert ext.status_code == 200
    ans = ext.json()["answer"]
    for forbidden in ("LogisticRegression", "JOSSE", "GEMINI_API_KEY", ".env", "Top SHAP Drivers", "ML Effort-Overrun"):
        assert forbidden not in ans
    assert "Live Project Snapshot" in ans
    assert "Uploaded Baseline Document Excerpts" in ans

    # Check live Gemini prompt distinguishes live workspace vs uploaded documents cleanly
    captured_prompts: list[str] = []
    mock_client = MagicMock()

    def _capture(*, model, contents):
        captured_prompts.append(contents)
        r = MagicMock()
        r.text = "Live tasks show delays; baseline plan in [charter.pdf, p.1]."
        return r

    mock_client.models.generate_content.side_effect = _capture
    cfg = Settings(
        _env_file=None,
        MONGODB_URI="",
        GEMINI_API_KEY="AIzaSyDummyStage3Key",
        JWT_SECRET_KEY="test-secret-key-for-unit-tests-at-least-32-chars",
        ENVIRONMENT="test",
    )
    client.app.dependency_overrides[get_settings] = lambda: cfg
    with patch("app.rag.qa_service.genai.Client", return_value=mock_client):
        gem_res = client.post(
            "/api/v1/chat/ask",
            headers=headers,
            json={"message": "Compare current schedule with charter", "project_id": pid},
        )
    assert gem_res.status_code == 200
    assert len(captured_prompts) == 1
    prompt_text = captured_prompts[0]
    assert "LIVE PROJECT WORKSPACE SUMMARY" in prompt_text
    assert "UPLOADED BASELINE DOCUMENT EXCERPTS" in prompt_text
    assert "LogisticRegression" not in prompt_text
    assert "JOSSE" not in prompt_text


def test_profile_update_and_password_change_security_flows(client: TestClient) -> None:
    # Unauthorized calls rejected cleanly
    assert client.patch("/api/v1/auth/me", json={"full_name": "Nobody"}).status_code == 401
    assert (
        client.post(
            "/api/v1/auth/change-password",
            json={"current_password": "a", "new_password": "StrongPassword999"},
        ).status_code
        == 401
    )

    old_token, headers = _register(client, "Original Name", "secuser@example.com", "OldPassword123!")

    # Reject invalid whitespace-only profile name
    assert client.patch("/api/v1/auth/me", headers=headers, json={"full_name": "   a   "}).status_code == 422

    # Valid profile update preserves role and email
    upd = client.patch("/api/v1/auth/me", headers=headers, json={"full_name": "Updated Manager Name"})
    assert upd.status_code == 200, upd.text
    upd_data = upd.json()
    assert upd_data["full_name"] == "Updated Manager Name"
    assert upd_data["email"] == "secuser@example.com"
    assert upd_data["role"] == "researcher"

    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["full_name"] == "Updated Manager Name"

    # Incorrect current password rejected with 400
    bad_pw = client.post(
        "/api/v1/auth/change-password",
        headers=headers,
        json={"current_password": "WrongPassword!", "new_password": "NewStrongPassword456!"},
    )
    assert bad_pw.status_code == 400
    assert "Current password is incorrect" in bad_pw.json()["detail"]

    # Reject matching current/new password
    same_pw = client.post(
        "/api/v1/auth/change-password",
        headers=headers,
        json={"current_password": "OldPassword123!", "new_password": "OldPassword123!"},
    )
    assert same_pw.status_code == 422

    # Successful password change revokes old JWT and issues fresh working token
    ok_pw = client.post(
        "/api/v1/auth/change-password",
        headers=headers,
        json={"current_password": "OldPassword123!", "new_password": "NewStrongPassword456!"},
    )
    assert ok_pw.status_code == 200, ok_pw.text
    ok_data = ok_pw.json()
    new_token = ok_data["access_token"]
    assert new_token != old_token

    # Old token is now revoked
    assert client.get("/api/v1/auth/me", headers=headers).status_code == 401
    # New token authenticates cleanly
    new_headers = {"Authorization": f"Bearer {new_token}"}
    assert client.get("/api/v1/auth/me", headers=new_headers).status_code == 200

    # Old password cannot log in; new password logs in
    assert (
        client.post(
            "/api/v1/auth/login",
            json={"email": "secuser@example.com", "password": "OldPassword123!"},
        ).status_code
        == 401
    )
    relogin = client.post(
        "/api/v1/auth/login",
        json={"email": "secuser@example.com", "password": "NewStrongPassword456!"},
    )
    assert relogin.status_code == 200
    assert relogin.json()["user"]["full_name"] == "Updated Manager Name"
