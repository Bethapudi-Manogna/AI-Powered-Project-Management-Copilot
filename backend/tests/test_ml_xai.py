"""Tests for Phase 4 ML delay/effort-overrun prediction, SHAP XAI, and Risk APIs."""

from datetime import date, timedelta

from fastapi.testclient import TestClient

from app.ml.features import FEATURE_NAMES_V2, classify_risk_tier
from app.ml.service import get_predictor


def _register_and_headers(client: TestClient, name: str, email: str) -> dict[str, str]:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": name, "email": email, "password": "StrongPassword123"},
    )
    assert res.status_code == 201, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_risk_tier_thresholds_and_feature_parity() -> None:
    assert classify_risk_tier(0.0) == "Low"
    assert classify_risk_tier(0.2999) == "Low"
    assert classify_risk_tier(0.30) == "Medium"
    assert classify_risk_tier(0.5499) == "Medium"
    assert classify_risk_tier(0.55) == "High"
    assert classify_risk_tier(0.7499) == "High"
    assert classify_risk_tier(0.75) == "Critical"

    predictor = get_predictor()
    assert predictor.feature_names == FEATURE_NAMES_V2


def test_ml_benchmark_and_what_if_prediction(client: TestClient) -> None:
    headers = _register_and_headers(client, "ML Researcher", "ml@example.com")

    bench = client.get("/api/v1/ml/benchmark", headers=headers)
    assert bench.status_code == 200, bench.text
    b_data = bench.json()
    assert b_data["selected_model"] in {"LogisticRegression", "RandomForest", "XGBoost"}
    assert set(b_data["models"].keys()) == {"LogisticRegression", "RandomForest", "XGBoost"}
    assert "DummyMajority" in b_data["baselines"]
    assert "before" in b_data["before_vs_after_test"]
    assert len(b_data["global_shap_importance"]) == len(FEATURE_NAMES_V2)

    wi = client.post(
        "/api/v1/ml/predict-what-if",
        headers=headers,
        json={
            "title": "Investigate intermittent race condition in distributed query engine",
            "description": "Complex legacy refactor with unknown concurrency regression risks.",
            "planned_hours": 40.0,
            "priority": "critical",
            "dependency_count": 3,
            "has_assignee": False,
        },
    )
    assert wi.status_code == 200, wi.text
    wi_data = wi.json()
    assert 0.0 <= wi_data["effort_overrun_probability"] <= 1.0
    assert wi_data["risk_level"] in {"Low", "Medium", "High", "Critical"}
    assert len(wi_data["shap_contributions"]) == len(FEATURE_NAMES_V2)
    assert set(wi_data["features_used"].keys()) == set(FEATURE_NAMES_V2)
    assert wi_data["features_used"]["nlp_uncertainty_count"] >= 3
    assert len(wi_data["recommendations"]) >= 1


def test_project_risk_assessment_explain_and_user_isolation(client: TestClient) -> None:
    headers_a = _register_and_headers(client, "Owner A", "ownera@example.com")
    headers_b = _register_and_headers(client, "Owner B", "ownerb@example.com")

    proj = client.post(
        "/api/v1/projects",
        headers=headers_a,
        json={"name": "Risk Eval Project", "status": "active"},
    ).json()
    pid = proj["id"]

    yesterday = (date.today() - timedelta(days=1)).isoformat()
    next_week = (date.today() + timedelta(days=7)).isoformat()

    t1 = client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={
            "project_id": pid,
            "task_code": "R-1",
            "title": "High-effort core migration",
            "description": "",
            "status": "blocked",
            "priority": "critical",
            "assignee": "Unassigned",
            "deadline": yesterday,
            "planned_hours": 32.0,
            "dependencies": ["R-0", "R-0B"],
        },
    ).json()

    client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={
            "project_id": pid,
            "task_code": "R-2",
            "title": "Completed documentation review",
            "status": "completed",
            "priority": "low",
            "assignee": "Alice",
            "deadline": next_week,
            "planned_hours": 2.0,
        },
    )

    risk = client.get(f"/api/v1/ml/projects/{pid}/risk", headers=headers_a)
    assert risk.status_code == 200, risk.text
    r_data = risk.json()
    assert r_data["total_tasks"] == 2
    assert r_data["open_tasks"] == 1
    assert r_data["overdue_tasks"] == 1
    assert r_data["project_risk_level"] in {"Low", "Medium", "High", "Critical"}
    assert len(r_data["project_recommendations"]) >= 1

    explain = client.get(f"/api/v1/ml/tasks/{t1['id']}/explain", headers=headers_a)
    assert explain.status_code == 200, explain.text
    e_data = explain.json()
    assert len(e_data["shap_contributions"]) == len(FEATURE_NAMES_V2)
    assert any(rec["category"] == "Schedule Control" for rec in e_data["recommendations"])
    assert any(rec["category"] == "Blocker Resolution" for rec in e_data["recommendations"])

    # Cross-user authorization check
    assert client.get(f"/api/v1/ml/projects/{pid}/risk", headers=headers_b).status_code == 403
    assert client.get(f"/api/v1/ml/tasks/{t1['id']}/explain", headers=headers_b).status_code == 403
