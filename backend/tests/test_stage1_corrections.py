"""Stage 1 regression & API compatibility tests covering backend fixes."""

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from pymongo.errors import ServerSelectionTimeoutError
import pytest

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.main import create_app
from app.rag.vector_store import VectorStoreManager, get_vector_store
from tests.conftest import FakeDatabase


def _register_headers(client: TestClient, email: str = "stage1@example.com") -> dict[str, str]:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Stage1 Auditor", "email": email, "password": "StrongPassword123"},
    )
    assert res.status_code == 201, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_version_alignment_and_production_jwt_secret_guard(fake_db: FakeDatabase) -> None:
    prod_bad_settings = Settings(
        _env_file=None,
        MONGODB_URI="",
        GEMINI_API_KEY="",
        ENVIRONMENT="production",
    )
    assert prod_bad_settings.is_jwt_secret_default() is True
    assert prod_bad_settings.APP_VERSION == "0.7.0"
    app = create_app()
    assert app.version == get_settings().APP_VERSION
    app.dependency_overrides[get_db] = lambda: fake_db

    with patch("app.main.get_settings", return_value=prod_bad_settings):
        with pytest.raises(RuntimeError, match="Default JWT_SECRET_KEY"):
            with TestClient(app):
                pass


def test_update_validation_analytics_limitations_and_benchmarks(client: TestClient) -> None:
    headers = _register_headers(client)
    proj = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Stage 1 Project", "start_date": "2026-12-01", "target_end_date": "2026-12-20"},
    )
    assert proj.status_code == 201
    pid = proj.json()["id"]

    bad_proj_patch = client.patch(
        f"/api/v1/projects/{pid}",
        headers=headers,
        json={"start_date": "2026-12-25", "target_end_date": "2026-12-10"},
    )
    assert bad_proj_patch.status_code == 422

    tomorrow = (date.today() + timedelta(days=2)).isoformat()
    task = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"project_id": pid, "task_code": "S1-1", "title": "Validate Update Schema", "deadline": tomorrow},
    ).json()

    bad_task_patch = client.patch(
        f"/api/v1/tasks/{task['id']}",
        headers=headers,
        json={"title": "   x   "},
    )
    assert bad_task_patch.status_code == 422

    ov = client.get(f"/api/v1/analytics/overview?project_id={pid}", headers=headers)
    assert ov.status_code == 200
    lim = ov.json()["model_limitations"]
    assert "is planned" not in lim["disclaimer"].lower()
    assert lim["external_test_roc_auc"] == 0.6238
    assert lim["external_test_ece"] == 0.0073

    rb = client.get("/api/v1/rag/benchmark", headers=headers)
    assert rb.status_code == 200
    b_data = rb.json()
    assert b_data["phase7"]["gemini_qa"]["answer_correctness_rate"] == 1.0
    assert b_data["phase9_comparative"]["table3_head_to_head"]["n"] == 7


def test_copilot_session_history_clear_and_gemini_candidate_fallback(client: TestClient) -> None:
    mem_vs = VectorStoreManager(in_memory=True)
    client.app.dependency_overrides[get_vector_store] = lambda: mem_vs
    configured_settings = Settings(
        _env_file=None,
        MONGODB_URI="",
        GEMINI_API_KEY="AIzaSyDummyTestKeyForStage1",
        JWT_SECRET_KEY="test-secret-key-for-stage1-tests-32chars",
        ENVIRONMENT="test",
    )
    client.app.dependency_overrides[get_settings] = lambda: configured_settings

    headers_a = _register_headers(client, "chata@example.com")
    headers_b = _register_headers(client, "chatb@example.com")
    pid = client.post("/api/v1/projects", headers=headers_a, json={"name": "Copilot Scope"}).json()["id"]

    # First candidate fails, fallback candidate succeeds on /chat/verify-gemini
    mock_client = MagicMock()
    ok_resp = MagicMock()
    ok_resp.text = "OK"

    def _side_effect(*, model, contents):
        if model == "gemini-3.5-flash-lite":
            raise RuntimeError("503 Unavailable")
        return ok_resp

    mock_client.models.generate_content.side_effect = _side_effect
    with patch("app.chat.router.genai.Client", return_value=mock_client):
        vres = client.post("/api/v1/chat/verify-gemini", headers=headers_a)
    assert vres.status_code == 200
    assert vres.json()["verified"] is True
    assert vres.json()["model"] == "gemini-flash-lite-latest"

    # Multi-turn Copilot passes prior turns cleanly & preserves session_id
    prompts_seen: list[str] = []

    def _qa_side_effect(*, model, contents):
        prompts_seen.append(contents)
        r = MagicMock()
        r.text = f"Answer for turn {len(prompts_seen)}."
        return r

    qa_client = MagicMock()
    qa_client.models.generate_content.side_effect = _qa_side_effect
    with patch("app.rag.qa_service.genai.Client", return_value=qa_client):
        t1 = client.post(
            "/api/v1/chat/ask",
            headers=headers_a,
            json={"message": "First question about budget", "project_id": pid, "session_id": "sess-xyz"},
        )
        assert t1.status_code == 200
        assert t1.json()["session_id"] == "sess-xyz"

        t2 = client.post(
            "/api/v1/chat/ask",
            headers=headers_a,
            json={"message": "Follow-up on previous answer", "project_id": pid, "session_id": "sess-xyz"},
        )
        assert t2.status_code == 200
        assert "First question about budget" in prompts_seen[1]

    # User B cannot clear User A's chat history
    assert client.delete(f"/api/v1/chat/history?project_id={pid}", headers=headers_b).status_code == 403
    clr = client.delete(f"/api/v1/chat/history?project_id={pid}", headers=headers_a)
    assert clr.status_code == 200
    assert clr.json()["deleted_count"] == 2
    assert client.get(f"/api/v1/chat/history?project_id={pid}", headers=headers_a).json() == []


def test_pymongo_failure_returns_503_json_instead_of_500(test_settings: Settings) -> None:
    class FailingUsersCollection:
        async def find_one(self, query):
            raise ServerSelectionTimeoutError("Simulated Atlas timeout")

    class FailingDatabase:
        def __getitem__(self, name: str):
            return FailingUsersCollection()

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = lambda: FailingDatabase()

    with patch("app.main.get_settings", return_value=test_settings):
        with TestClient(app) as tc:
            res = tc.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "DB Down",
                    "email": "down@example.com",
                    "password": "StrongPassword123",
                },
            )
    assert res.status_code == 503
    assert "Database service is temporarily unavailable" in res.json()["detail"]
    assert "ServerSelectionTimeoutError" in res.json()["detail"]
