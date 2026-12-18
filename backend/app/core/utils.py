"""Shared validation and ownership helpers."""

from datetime import date, datetime, timezone
from typing import Any

from bson import ObjectId
from fastapi import HTTPException, status


def parse_object_id(raw_id: str, label: str = "resource") -> ObjectId:
    """Validate and convert a string ID into a BSON ObjectId."""
    if not ObjectId.is_valid(raw_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label} ID format.",
        )
    return ObjectId(raw_id)


def utc_now() -> datetime:
    """Return current UTC datetime."""
    return datetime.now(timezone.utc)


def utc_today() -> date:
    """Return current UTC date."""
    return datetime.now(timezone.utc).date()


def compute_task_rollup(tasks: list[dict[str, Any]], today: date | None = None) -> dict[str, Any]:
    """Compute consistent task completion, overdue, blocker, progress, and effort metrics."""
    ref_today = today or utc_today()
    total = len(tasks)
    if total == 0:
        return {
            "task_count": 0,
            "completed_tasks": 0,
            "in_progress_tasks": 0,
            "blocked_tasks": 0,
            "overdue_tasks": 0,
            "avg_progress": 0.0,
            "completion_rate": 0.0,
            "planned_hours": 0.0,
        }

    completed = 0
    in_progress = 0
    blocked = 0
    overdue = 0
    progress_sum = 0
    planned_sum = 0.0
    for task in tasks:
        task_status = task.get("status", "todo")
        progress_sum += int(task.get("progress", 0))
        planned_sum += float(task.get("planned_hours", 0.0) or 0.0)
        if task_status == "completed":
            completed += 1
        else:
            if task_status == "in_progress":
                in_progress += 1
            elif task_status == "blocked":
                blocked += 1
            deadline_str = task.get("deadline")
            if deadline_str and date.fromisoformat(str(deadline_str)[:10]) < ref_today:
                overdue += 1

    return {
        "task_count": total,
        "completed_tasks": completed,
        "in_progress_tasks": in_progress,
        "blocked_tasks": blocked,
        "overdue_tasks": overdue,
        "avg_progress": round(progress_sum / total, 1),
        "completion_rate": round((completed / total) * 100, 1),
        "planned_hours": round(planned_sum, 1),
    }


async def get_owned_project(db: Any, project_id: str, owner_id: str) -> dict[str, Any]:
    """Fetch a project by ID and verify ownership, raising 404 or 403 otherwise."""
    oid = parse_object_id(project_id, "project")
    project = await db["projects"].find_one({"_id": oid})
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )
    if project.get("owner_id") != owner_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this project.",
        )
    return project


async def get_owned_task(db: Any, task_id: str, owner_id: str) -> dict[str, Any]:
    """Fetch a task by ID and verify ownership, raising 404 or 403 otherwise."""
    oid = parse_object_id(task_id, "task")
    task = await db["tasks"].find_one({"_id": oid})
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found.",
        )
    if task.get("owner_id") != owner_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this task.",
        )
    return task
