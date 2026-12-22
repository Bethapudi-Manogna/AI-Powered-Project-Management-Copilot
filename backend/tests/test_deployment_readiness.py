"""Deployment readiness tests: CORS parsing, rate limiting, upload limits, security headers, and ChromaDB persistence sync."""

from pathlib import Path
import tempfile
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.main import create_app
from app.rag.vector_store import VectorStoreManager, get_vector_store
from tests.conftest import FakeDatabase
from tests.test_documents_rag_chat import _make_two_page_pdf_bytes


def test_cors_origin_parsing_supports_comma_separated_and_json() -> None:
    s_csv = Settings(
        _env_file=None,
        MONGODB_URI="",
        GEMINI_API_KEY="",
        JWT_SECRET_KEY="test-secret-key-for-unit-tests-at-least-32-chars",
        CORS_ORIGINS="https://copilot.vercel.app/, http://localhost:5173 ",
    )
    assert s_csv.CORS_ORIGINS == ["https://copilot.vercel.app", "http://localhost:5173"]

    s_json = Settings(
        _env_file=None,
        MONGODB_URI="",
        GEMINI_API_KEY="",
        JWT_SECRET_KEY="test-secret-key-for-unit-tests-at-least-32-chars",
        CORS_ORIGINS='["https://prod.example.com/"]',
    )
    assert s_json.CORS_ORIGINS == ["https://prod.example.com"]


def test_security_headers_and_rate_limiter_enforced_when_not_test_env(fake_db: FakeDatabase) -> None:
    prod_like = Settings(
        _env_file=None,
        MONGODB_URI="",
        GEMINI_API_KEY="",
        JWT_SECRET_KEY="strong-random-production-secret-key-at-least-32-bytes",
        ENVIRONMENT="production",
        CORS_ORIGINS="https://copilot.vercel.app",
        RATE_LIMIT_REQUESTS_PER_MINUTE=5,
        RATE_LIMIT_AUTH_PER_MINUTE=2,
    )
    with patch("app.main.get_settings", return_value=prod_like):
        app = create_app()
        app.dependency_overrides[get_settings] = lambda: prod_like
        app.dependency_overrides[get_db] = lambda: fake_db

        with TestClient(app) as tc:
            health = tc.get("/api/v1/health")
            assert health.status_code == 200
            assert health.headers.get("x-content-type-options") == "nosniff"
            assert health.headers.get("x-frame-options") == "DENY"

            # Exceed auth limit (2/min) cleanly with HTTP 429
            r1 = tc.post("/api/v1/auth/login", json={"email": "x@example.com", "password": "bad"})
            r2 = tc.post("/api/v1/auth/login", json={"email": "x@example.com", "password": "bad"})
            r3 = tc.post("/api/v1/auth/login", json={"email": "x@example.com", "password": "bad"})
            assert r1.status_code == 401
            assert r2.status_code == 401
            assert r3.status_code == 429
            assert "Retry-After" in r3.headers


def test_chromadb_rehydrates_from_mongodb_after_ephemeral_restart(fake_db: FakeDatabase, test_settings: Settings) -> None:
    with tempfile.TemporaryDirectory() as td:
        persist_dir_1 = Path(td) / "run1"
        persist_dir_2 = Path(td) / "run2_after_restart"

        app = create_app()
        app.dependency_overrides[get_settings] = lambda: test_settings
        app.dependency_overrides[get_db] = lambda: fake_db

        vs1 = VectorStoreManager(persist_dir=persist_dir_1)
        app.dependency_overrides[get_vector_store] = lambda: vs1

        with TestClient(app) as tc:
            reg = tc.post(
                "/api/v1/auth/register",
                json={"full_name": "Persist Owner", "email": "persist@example.com", "password": "StrongPassword123!"},
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            pid = tc.post("/api/v1/projects", headers=headers, json={"name": "Restart Persist Project"}).json()["id"]

            up = tc.post(
                f"/api/v1/documents/upload?project_id={pid}",
                headers=headers,
                files={"file": ("phoenix_charter.pdf", _make_two_page_pdf_bytes(), "application/pdf")},
            )
            assert up.status_code == 201
            assert vs1.count() >= 2

        # Simulate container spin-down wiping local ChromaDB directory completely (fresh empty persist_dir_2)
        vs2 = VectorStoreManager(persist_dir=persist_dir_2)
        assert vs2.count() == 0
        app.dependency_overrides[get_vector_store] = lambda: vs2

        with TestClient(app) as tc:
            ask = tc.post(
                "/api/v1/rag/ask",
                headers=headers,
                json={
                    "question": "What is the contingency budget reserve and ISO compliance standard?",
                    "project_id": pid,
                    "mode": "hybrid",
                    "top_k": 3,
                },
            )
            assert ask.status_code == 200, ask.text
            data = ask.json()
            assert len(data["citations"]) >= 1
            assert data["citations"][0]["filename"] == "phoenix_charter.pdf"
            assert any(ch["semantic_score"] is not None for ch in data["retrieved_chunks"])
            assert vs2.count() >= 2


def test_upload_size_limits_reject_oversized_csv_and_pdf(client: TestClient) -> None:
    reg = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Limit Tester", "email": "limit@example.com", "password": "StrongPassword123!"},
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
    pid = client.post("/api/v1/projects", headers=headers, json={"name": "Limits Project"}).json()["id"]

    # Override tiny limits for deterministic test
    small_settings = Settings(
        _env_file=None,
        MONGODB_URI="",
        GEMINI_API_KEY="",
        JWT_SECRET_KEY="test-secret-key-for-unit-tests-at-least-32-chars",
        ENVIRONMENT="test",
        MAX_CSV_UPLOAD_MB=0,
        MAX_PDF_UPLOAD_MB=0,
    )
    client.app.dependency_overrides[get_settings] = lambda: small_settings

    bad_csv = client.post(
        f"/api/v1/tasks/upload-csv?project_id={pid}",
        headers=headers,
        files={"file": ("tasks.csv", b"title,deadline\nTask 1,2026-12-30\n", "text/csv")},
    )
    assert bad_csv.status_code == 413

    bad_pdf = client.post(
        f"/api/v1/documents/upload?project_id={pid}",
        headers=headers,
        files={"file": ("spec.pdf", b"%PDF-1.4\n...", "application/pdf")},
    )
    assert bad_pdf.status_code == 413
