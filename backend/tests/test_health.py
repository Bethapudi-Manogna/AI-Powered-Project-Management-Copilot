"""Tests for the Phase 2 health-check endpoint."""

from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app


def _override_unconfigured_settings() -> Settings:
    """Provide deterministic settings without external Atlas or Gemini credentials."""
    return Settings(
        _env_file=None,
        MONGODB_URI="",
        GEMINI_API_KEY="",
        ENVIRONMENT="test",
    )


def test_health_endpoint_v1_returns_ok() -> None:
    """Verify /api/v1/health returns 200 and expected readiness structure."""
    app = create_app()
    app.dependency_overrides[get_settings] = _override_unconfigured_settings

    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["environment"] == "test"
    assert payload["checks"]["api"] == "up"
    assert payload["checks"]["mongodb"]["configured"] is False
    assert payload["checks"]["mongodb"]["connected"] is False
    assert payload["checks"]["gemini"]["configured"] is False


def test_root_health_endpoint_returns_ok() -> None:
    """Verify /health alias returns 200 OK."""
    app = create_app()
    app.dependency_overrides[get_settings] = _override_unconfigured_settings

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
