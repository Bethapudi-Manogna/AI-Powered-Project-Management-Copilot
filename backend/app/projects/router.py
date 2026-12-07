"""Project CRUD routes scoped strictly to the authenticated user."""

from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.dependencies import get_current_user
from app.core.database import get_db
from app.core.utils import get_owned_project, utc_now, utc_today
from app.projects.schemas import ProjectCreate, ProjectResponse, ProjectUpdate
from app.rag.vector_store import VectorStoreManager, get_vector_store

router = APIRouter(prefix="/projects", tags=["projects"])


def _compute_rollup(tasks: list[dict[str, Any]], today: date) -> dict[str, Any]:
    total = len(tasks)
    if total == 0:
        return {
            "task_count": 0,
            "completed_tasks": 0,
            "overdue_tasks": 0,
            "avg_progress": 0.0,
        }

    completed = 0
    overdue = 0
    progress_sum = 0
    for task in tasks:
        task_status = task.get("status", "todo")
        progress_sum += int(task.get("progress", 0))
        if task_status == "completed":
            completed += 1
        else:
            deadline_str = task.get("deadline")
            if deadline_str and date.fromisoformat(deadline_str) < today:
                overdue += 1

    return {
        "task_count": total,
        "completed_tasks": completed,
        "overdue_tasks": overdue,
        "avg_progress": round(progress_sum / total, 1),
    }


def _serialize_project(doc: dict[str, Any], rollup: dict[str, Any]) -> ProjectResponse:
    return ProjectResponse(
        id=str(doc["_id"]),
        owner_id=doc["owner_id"],
        name=doc["name"],
        description=doc.get("description", ""),
        status=doc.get("status", "active"),
        start_date=date.fromisoformat(doc["start_date"]) if doc.get("start_date") else None,
        target_end_date=(
            date.fromisoformat(doc["target_end_date"]) if doc.get("target_end_date") else None
        ),
        budget=doc.get("budget"),
        task_count=rollup["task_count"],
        completed_tasks=rollup["completed_tasks"],
        overdue_tasks=rollup["overdue_tasks"],
        avg_progress=rollup["avg_progress"],
        created_at=doc["created_at"],
        updated_at=doc["updated_at"],
    )


@router.get("", response_model=list[ProjectResponse])
async def list_projects(
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> list[ProjectResponse]:
    """List all projects owned by the authenticated user."""
    owner_id = current_user["id"]
    projects = await db["projects"].find({"owner_id": owner_id}).sort("updated_at", -1).to_list(None)
    tasks = await db["tasks"].find({"owner_id": owner_id}).to_list(None)

    tasks_by_project: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        tasks_by_project.setdefault(task["project_id"], []).append(task)

    today = utc_today()
    return [
        _serialize_project(proj, _compute_rollup(tasks_by_project.get(str(proj["_id"]), []), today))
        for proj in projects
    ]


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
async def create_project(
    payload: ProjectCreate,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> ProjectResponse:
    """Create a new project owned by the authenticated user."""
    now = utc_now()
    doc: dict[str, Any] = {
        "owner_id": current_user["id"],
        "name": payload.name,
        "description": payload.description,
        "status": payload.status,
        "start_date": payload.start_date.isoformat() if payload.start_date else None,
        "target_end_date": (
            payload.target_end_date.isoformat() if payload.target_end_date else None
        ),
        "budget": payload.budget,
        "created_at": now,
        "updated_at": now,
    }
    result = await db["projects"].insert_one(doc)
    doc["_id"] = result.inserted_id
    return _serialize_project(doc, _compute_rollup([], utc_today()))


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(
    project_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> ProjectResponse:
    """Fetch a single project owned by the authenticated user."""
    owner_id = current_user["id"]
    project = await get_owned_project(db, project_id, owner_id)
    tasks = await db["tasks"].find({"owner_id": owner_id, "project_id": project_id}).to_list(None)
    return _serialize_project(project, _compute_rollup(tasks, utc_today()))


@router.patch("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: str,
    payload: ProjectUpdate,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> ProjectResponse:
    """Update fields on an existing project owned by the authenticated user."""
    owner_id = current_user["id"]
    existing = await get_owned_project(db, project_id, owner_id)

    updates = payload.model_dump(exclude_unset=True)
    merged_start = (
        updates["start_date"].isoformat()
        if "start_date" in updates and updates["start_date"] is not None
        else (None if "start_date" in updates else existing.get("start_date"))
    )
    merged_end = (
        updates["target_end_date"].isoformat()
        if "target_end_date" in updates and updates["target_end_date"] is not None
        else (None if "target_end_date" in updates else existing.get("target_end_date"))
    )
    if merged_start and merged_end and date.fromisoformat(merged_start) > date.fromisoformat(merged_end):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="target_end_date must be on or after start_date.",
        )

    set_fields: dict[str, Any] = {"updated_at": utc_now()}
    for key, value in updates.items():
        if isinstance(value, date):
            set_fields[key] = value.isoformat()
        else:
            set_fields[key] = value

    await db["projects"].update_one({"_id": existing["_id"]}, {"$set": set_fields})
    updated = await get_owned_project(db, project_id, owner_id)
    tasks = await db["tasks"].find({"owner_id": owner_id, "project_id": project_id}).to_list(None)
    return _serialize_project(updated, _compute_rollup(tasks, utc_today()))


@router.delete("/{project_id}", status_code=status.HTTP_200_OK)
async def delete_project(
    project_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
    vector_store: VectorStoreManager = Depends(get_vector_store),
) -> dict[str, Any]:
    """Delete a project and cascade-delete all tasks, documents, chunks, and vectors."""
    owner_id = current_user["id"]
    project = await get_owned_project(db, project_id, owner_id)
    deleted_tasks = await db["tasks"].delete_many(
        {"owner_id": owner_id, "project_id": project_id}
    )
    await db["document_chunks"].delete_many({"owner_id": owner_id, "project_id": project_id})
    await db["documents"].delete_many({"owner_id": owner_id, "project_id": project_id})
    vector_store.delete_project_chunks(project_id=project_id, owner_id=owner_id)
    await db["projects"].delete_one({"_id": project["_id"], "owner_id": owner_id})
    return {
        "message": "Project deleted successfully.",
        "deleted_tasks_count": deleted_tasks.deleted_count,
    }
