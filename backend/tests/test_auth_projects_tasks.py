"""End-to-end Phase 3 API tests for auth, projects, tasks, CSV, and dashboard."""

from datetime import date, timedelta

from fastapi.testclient import TestClient


def _register_and_headers(client: TestClient, name: str, email: str, password: str = "StrongPass123") -> tuple[dict[str, str], dict]:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": name, "email": email, "password": password},
    )
    assert res.status_code == 201, res.text
    data = res.json()
    return {"Authorization": f"Bearer {data['access_token']}"}, data


def test_auth_register_login_me_and_logout_revocation(client: TestClient) -> None:
    headers, reg_data = _register_and_headers(client, "Alice Researcher", "Alice@Example.com")
    assert reg_data["user"]["email"] == "alice@example.com"

    dup = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Alice Two", "email": "alice@example.com", "password": "StrongPass123"},
    )
    assert dup.status_code == 409

    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "wrong"},
    )
    assert bad_login.status_code == 401

    login_res = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "StrongPass123"},
    )
    assert login_res.status_code == 200
    login_headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

    me_res = client.get("/api/v1/auth/me", headers=login_headers)
    assert me_res.status_code == 200
    assert me_res.json()["full_name"] == "Alice Researcher"

    logout_res = client.post("/api/v1/auth/logout", headers=login_headers)
    assert logout_res.status_code == 200

    revoked_me = client.get("/api/v1/auth/me", headers=login_headers)
    assert revoked_me.status_code == 401

    # Original registration token still works until logged out
    assert client.get("/api/v1/auth/me", headers=headers).status_code == 200


def test_user_authorization_isolation_projects_and_tasks(client: TestClient) -> None:
    headers_a, _ = _register_and_headers(client, "User A", "a@example.com")
    headers_b, _ = _register_and_headers(client, "User B", "b@example.com")

    create_proj = client.post(
        "/api/v1/projects",
        headers=headers_a,
        json={"name": "Alpha Copilot", "description": "Research project", "status": "active"},
    )
    assert create_proj.status_code == 201
    proj_id = create_proj.json()["id"]

    # User B cannot see User A's projects in list or access directly
    assert client.get("/api/v1/projects", headers=headers_b).json() == []
    assert client.get(f"/api/v1/projects/{proj_id}", headers=headers_b).status_code == 403
    assert (
        client.patch(f"/api/v1/projects/{proj_id}", headers=headers_b, json={"name": "Hijack"}).status_code
        == 403
    )
    assert client.delete(f"/api/v1/projects/{proj_id}", headers=headers_b).status_code == 403

    # User A creates a task; User B cannot access or mutate it
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    task_res = client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={
            "project_id": proj_id,
            "task_code": "A-1",
            "title": "Collect Benchmark Dataset",
            "priority": "high",
            "assignee": "Alice",
            "deadline": tomorrow,
            "progress": 40,
        },
    )
    assert task_res.status_code == 201
    task_id = task_res.json()["id"]

    assert client.get("/api/v1/tasks", headers=headers_b).json() == []
    assert client.get(f"/api/v1/tasks/{task_id}", headers=headers_b).status_code == 403
    assert (
        client.patch(f"/api/v1/tasks/{task_id}", headers=headers_b, json={"progress": 90}).status_code
        == 403
    )
    assert client.delete(f"/api/v1/tasks/{task_id}", headers=headers_b).status_code == 403


def test_project_task_crud_dashboard_and_cascade_delete(client: TestClient) -> None:
    headers, _ = _register_and_headers(client, "Lead PM", "lead@example.com")

    proj = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Phase 3 Suite", "status": "active", "budget": 15000},
    ).json()
    pid = proj["id"]

    yesterday = (date.today() - timedelta(days=2)).isoformat()
    in_two_days = (date.today() + timedelta(days=2)).isoformat()

    t1 = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "project_id": pid,
            "task_code": "T-01",
            "title": "Overdue Literature Review",
            "status": "in_progress",
            "priority": "critical",
            "assignee": "Bob",
            "deadline": yesterday,
            "progress": 50,
        },
    )
    assert t1.status_code == 201
    assert t1.json()["is_overdue"] is True

    t2 = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "project_id": pid,
            "task_code": "T-02",
            "title": "Finalize API Contracts",
            "status": "completed",
            "priority": "high",
            "assignee": "Carol",
            "deadline": in_two_days,
            "progress": 80,  # auto-synced to 100 when completed
            "dependencies": ["T-01"],
        },
    )
    assert t2.status_code == 201
    assert t2.json()["progress"] == 100
    assert t2.json()["dependency_count"] == 1

    # Self-dependency should be rejected
    bad_dep = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "project_id": pid,
            "task_code": "T-03",
            "title": "Circular Task",
            "deadline": in_two_days,
            "dependencies": ["T-03"],
        },
    )
    assert bad_dep.status_code == 422

    summary = client.get("/api/v1/dashboard/summary", headers=headers)
    assert summary.status_code == 200
    data = summary.json()
    assert data["kpis"]["total_projects"] == 1
    assert data["kpis"]["total_tasks"] == 2
    assert data["kpis"]["completed_tasks"] == 1
    assert data["kpis"]["overdue_tasks"] == 1
    assert data["kpis"]["completion_rate"] == 50.0
    assert len(data["overdue_task_list"]) == 1
    assert data["overdue_task_list"][0]["days_overdue"] == 2

    # Deleting project cascades to tasks
    del_res = client.delete(f"/api/v1/projects/{pid}", headers=headers)
    assert del_res.status_code == 200
    assert del_res.json()["deleted_tasks_count"] == 2
    assert client.get("/api/v1/tasks", headers=headers).json() == []


def test_csv_upload_validation_and_success(client: TestClient) -> None:
    headers, _ = _register_and_headers(client, "CSV User", "csv@example.com")
    pid = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "CSV Import Project"},
    ).json()["id"]

    # Download template
    tpl = client.get("/api/v1/tasks/csv-template")
    assert tpl.status_code == 200
    assert "task_code,title" in tpl.text

    # Reject non-CSV extension
    non_csv = client.post(
        f"/api/v1/tasks/upload-csv?project_id={pid}",
        headers=headers,
        files={"file": ("tasks.txt", b"title,deadline\nTest,2026-12-20\n", "text/plain")},
    )
    assert non_csv.status_code == 400

    # Invalid CSV returns 422 with row-level error details and inserts 0 rows
    bad_csv = (
        "task_code,title,status,priority,deadline,progress\n"
        "C-1,Valid Row,todo,high,2026-12-20,25\n"
        "C-2,Bad Date Row,todo,urgent,not-a-date,150\n"
    ).encode("utf-8")
    bad_res = client.post(
        f"/api/v1/tasks/upload-csv?project_id={pid}",
        headers=headers,
        files={"file": ("bad.csv", bad_csv, "text/csv")},
    )
    assert bad_res.status_code == 422
    detail = bad_res.json()["detail"]
    assert detail["error_count"] >= 1
    assert client.get(f"/api/v1/tasks?project_id={pid}", headers=headers).json() == []

    # Valid CSV inserts all rows
    good_csv = (
        "task_code,title,description,status,priority,assignee,start_date,deadline,planned_hours,progress,dependencies\n"
        "C-10,Ingest Dataset,Load clean CSV,completed,high,Alice,2026-12-01,2026-12-05,6,100,\n"
        "C-11,Feature Audit,Verify no leakage,in_progress,critical,Bob,2026-12-06,2026-12-20,12,45,C-10\n"
    ).encode("utf-8")
    ok_res = client.post(
        f"/api/v1/tasks/upload-csv?project_id={pid}",
        headers=headers,
        files={"file": ("good.csv", good_csv, "text/csv")},
    )
    assert ok_res.status_code == 201, ok_res.text
    body = ok_res.json()
    assert body["inserted_count"] == 2
    assert body["tasks"][1]["dependencies"] == ["C-10"]
