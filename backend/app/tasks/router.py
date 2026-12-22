"""Task management and CSV upload API routes."""

from datetime import date
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import PlainTextResponse

from app.auth.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.utils import get_owned_project, get_owned_task, utc_now, utc_today
from app.tasks.csv_parser import CSV_TEMPLATE_CONTENT, parse_tasks_csv
from app.tasks.schemas import (
    CSVUploadResponse,
    TaskCreate,
    TaskResponse,
    TaskUpdate,
)

router = APIRouter(prefix="/tasks", tags=["tasks"])


def _generate_task_code() -> str:
    return f"TSK-{uuid4().hex[:6].upper()}"


def _serialize_task(
    doc: dict[str, Any],
    project_names: dict[str, str],
    today: date,
) -> TaskResponse:
    deadline_date = date.fromisoformat(doc["deadline"])
    start_date_val = date.fromisoformat(doc["start_date"]) if doc.get("start_date") else None
    task_status = doc.get("status", "todo")
    days_remaining = (deadline_date - today).days
    is_overdue = deadline_date < today and task_status != "completed"
    deps = list(doc.get("dependencies", []))
    return TaskResponse(
        id=str(doc["_id"]),
        owner_id=doc["owner_id"],
        project_id=doc["project_id"],
        project_name=project_names.get(doc["project_id"], ""),
        task_code=doc.get("task_code", ""),
        title=doc["title"],
        description=doc.get("description", ""),
        status=task_status,
        priority=doc.get("priority", "medium"),
        assignee=doc.get("assignee", "Unassigned"),
        start_date=start_date_val,
        deadline=deadline_date,
        planned_hours=float(doc.get("planned_hours", 8.0)),
        progress=int(doc.get("progress", 0)),
        dependencies=deps,
        dependency_count=len(deps),
        is_overdue=is_overdue,
        days_remaining=days_remaining,
        created_at=doc["created_at"],
        updated_at=doc["updated_at"],
    )


async def _project_name_map(db: Any, owner_id: str) -> dict[str, str]:
    projects = await db["projects"].find({"owner_id": owner_id}).to_list(None)
    return {str(proj["_id"]): proj["name"] for proj in projects}


@router.get("/csv-template")
async def download_csv_template() -> PlainTextResponse:
    """Download a sample CSV template matching the Phase 3 task import schema."""
    return PlainTextResponse(
        content=CSV_TEMPLATE_CONTENT,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="tasks_template.csv"'},
    )


@router.get("", response_model=list[TaskResponse])
async def list_tasks(
    project_id: str | None = Query(default=None),
    task_status: str | None = Query(default=None, alias="status"),
    priority: str | None = Query(default=None),
    overdue_only: bool = Query(default=False),
    search: str | None = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> list[TaskResponse]:
    """List tasks owned by the authenticated user with optional filters."""
    owner_id = current_user["id"]
    query: dict[str, Any] = {"owner_id": owner_id}
    if project_id:
        await get_owned_project(db, project_id, owner_id)
        query["project_id"] = project_id
    if task_status:
        query["status"] = task_status
    if priority:
        query["priority"] = priority

    docs = await db["tasks"].find(query).sort("deadline", 1).to_list(None)
    names = await _project_name_map(db, owner_id)
    today = utc_today()
    items = [_serialize_task(doc, names, today) for doc in docs]

    if overdue_only:
        items = [item for item in items if item.is_overdue]

    if search and search.strip():
        needle = search.strip().lower()
        items = [
            item
            for item in items
            if needle in item.title.lower()
            or needle in item.assignee.lower()
            or needle in item.task_code.lower()
        ]

    return items


@router.post("", response_model=TaskResponse, status_code=status.HTTP_201_CREATED)
async def create_task(
    payload: TaskCreate,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> TaskResponse:
    """Create a task inside an owned project."""
    owner_id = current_user["id"]
    project = await get_owned_project(db, payload.project_id, owner_id)
    now = utc_now()
    task_code = payload.task_code or _generate_task_code()

    doc: dict[str, Any] = {
        "owner_id": owner_id,
        "project_id": payload.project_id,
        "task_code": task_code,
        "title": payload.title,
        "description": payload.description,
        "status": payload.status,
        "priority": payload.priority,
        "assignee": payload.assignee,
        "start_date": payload.start_date.isoformat() if payload.start_date else None,
        "deadline": payload.deadline.isoformat(),
        "planned_hours": float(payload.planned_hours),
        "progress": int(payload.progress),
        "dependencies": list(payload.dependencies),
        "created_at": now,
        "updated_at": now,
    }
    result = await db["tasks"].insert_one(doc)
    doc["_id"] = result.inserted_id
    await db["projects"].update_one({"_id": project["_id"]}, {"$set": {"updated_at": now}})
    return _serialize_task(doc, {payload.project_id: project["name"]}, utc_today())


@router.post("/upload-csv", response_model=CSVUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_tasks_csv(
    project_id: str = Query(..., description="Target project ID for imported tasks."),
    skip_invalid: bool = Query(
        default=False,
        description="If true, insert valid rows even when some rows contain validation errors.",
    ),
    file: UploadFile = File(...),
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Any = Depends(get_db),
) -> CSVUploadResponse:
    """Validate and batch-import tasks from a CSV file into a project."""
    owner_id = current_user["id"]
    project = await get_owned_project(db, project_id, owner_id)

    filename = (file.filename or "").lower()
    if not filename.endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv files are accepted for task batch upload.",
        )

    raw_bytes = await file.read()
    max_csv_bytes = settings.MAX_CSV_UPLOAD_MB * 1024 * 1024
    if len(raw_bytes) > max_csv_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"CSV file exceeds the {settings.MAX_CSV_UPLOAD_MB} MB upload limit.",
        )
    valid_tasks, errors, total_rows = parse_tasks_csv(raw_bytes)

    if errors and (not skip_invalid or len(valid_tasks) == 0):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "message": "CSV validation failed.",
                "total_rows": total_rows,
                "error_count": len(errors),
                "errors": [err.model_dump() for err in errors],
            },
        )

    now = utc_now()
    docs_to_insert: list[dict[str, Any]] = []
    for item in valid_tasks:
        docs_to_insert.append(
            {
                "owner_id": owner_id,
                "project_id": project_id,
                "task_code": item.task_code or _generate_task_code(),
                "title": item.title,
                "description": item.description,
                "status": item.status,
                "priority": item.priority,
                "assignee": item.assignee,
                "start_date": item.start_date.isoformat() if item.start_date else None,
                "deadline": item.deadline.isoformat(),
                "planned_hours": float(item.planned_hours),
                "progress": int(item.progress),
                "dependencies": list(item.dependencies),
                "created_at": now,
                "updated_at": now,
            }
        )

    inserted_docs: list[dict[str, Any]] = []
    if docs_to_insert:
        result = await db["tasks"].insert_many(docs_to_insert)
        for doc, inserted_id in zip(docs_to_insert, result.inserted_ids):
            doc["_id"] = inserted_id
            inserted_docs.append(doc)
        await db["projects"].update_one({"_id": project["_id"]}, {"$set": {"updated_at": now}})

    today = utc_today()
    project_names = {project_id: project["name"]}
    return CSVUploadResponse(
        project_id=project_id,
        total_rows=total_rows,
        inserted_count=len(inserted_docs),
        skipped_count=max(0, total_rows - len(inserted_docs)),
        errors=errors,
        tasks=[_serialize_task(doc, project_names, today) for doc in inserted_docs],
    )


@router.get("/{task_id}", response_model=TaskResponse)
async def get_task(
    task_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> TaskResponse:
    """Fetch a single task owned by the authenticated user."""
    owner_id = current_user["id"]
    doc = await get_owned_task(db, task_id, owner_id)
    names = await _project_name_map(db, owner_id)
    return _serialize_task(doc, names, utc_today())


@router.patch("/{task_id}", response_model=TaskResponse)
async def update_task(
    task_id: str,
    payload: TaskUpdate,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> TaskResponse:
    """Update task details, progress, priority, dependencies, or deadline."""
    owner_id = current_user["id"]
    existing = await get_owned_task(db, task_id, owner_id)
    updates = payload.model_dump(exclude_unset=True)

    merged_start = (
        updates["start_date"].isoformat()
        if "start_date" in updates and updates["start_date"] is not None
        else (None if "start_date" in updates else existing.get("start_date"))
    )
    merged_deadline = (
        updates["deadline"].isoformat()
        if "deadline" in updates and updates["deadline"] is not None
        else existing["deadline"]
    )
    if merged_start and date.fromisoformat(merged_start) > date.fromisoformat(merged_deadline):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="deadline must be on or after start_date.",
        )

    merged_code = (
        updates["task_code"].strip().upper()
        if updates.get("task_code")
        else existing.get("task_code", "")
    )
    merged_deps = (
        [d.strip() for d in updates["dependencies"] if d.strip()]
        if "dependencies" in updates and updates["dependencies"] is not None
        else existing.get("dependencies", [])
    )
    if merged_code and merged_code in {d.upper() for d in merged_deps}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="A task cannot depend on itself.",
        )

    now = utc_now()
    set_fields: dict[str, Any] = {"updated_at": now}
    for key, value in updates.items():
        if isinstance(value, date):
            set_fields[key] = value.isoformat()
        elif key == "task_code" and value is not None:
            set_fields[key] = value.strip().upper()
        elif key == "dependencies" and value is not None:
            set_fields[key] = merged_deps
        elif key == "title" and value is not None:
            set_fields[key] = value.strip()
        elif key == "assignee" and value is not None:
            set_fields[key] = value.strip() or "Unassigned"
        else:
            set_fields[key] = value

    if set_fields.get("status") == "completed" and "progress" not in set_fields:
        set_fields["progress"] = 100

    await db["tasks"].update_one({"_id": existing["_id"]}, {"$set": set_fields})
    updated = await get_owned_task(db, task_id, owner_id)
    names = await _project_name_map(db, owner_id)
    return _serialize_task(updated, names, utc_today())


@router.delete("/{task_id}", status_code=status.HTTP_200_OK)
async def delete_task(
    task_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> dict[str, str]:
    """Delete a task owned by the authenticated user."""
    owner_id = current_user["id"]
    existing = await get_owned_task(db, task_id, owner_id)
    await db["tasks"].delete_one({"_id": existing["_id"], "owner_id": owner_id})
    return {"message": "Task deleted successfully."}
