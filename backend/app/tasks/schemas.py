"""Pydantic schemas for task management and CSV batch ingestion."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

TaskStatus = Literal["todo", "in_progress", "blocked", "completed"]
TaskPriority = Literal["low", "medium", "high", "critical"]


class TaskBase(BaseModel):
    """Shared validated task fields."""

    task_code: str | None = Field(default=None, max_length=40)
    title: str = Field(min_length=2, max_length=160)
    description: str = Field(default="", max_length=2000)
    status: TaskStatus = "todo"
    priority: TaskPriority = "medium"
    assignee: str = Field(default="Unassigned", max_length=100)
    start_date: date | None = None
    deadline: date
    planned_hours: float = Field(default=8.0, ge=0, le=10000)
    progress: int = Field(default=0, ge=0, le=100)
    dependencies: list[str] = Field(default_factory=list)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Task title must be at least 2 characters.")
        return cleaned

    @field_validator("task_code")
    @classmethod
    def clean_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        return cleaned or None

    @field_validator("assignee")
    @classmethod
    def clean_assignee(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned or "Unassigned"

    @field_validator("dependencies")
    @classmethod
    def clean_dependencies(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned_list: list[str] = []
        for item in value:
            token = item.strip()
            if token and token not in seen:
                seen.add(token)
                cleaned_list.append(token)
        return cleaned_list

    @model_validator(mode="after")
    def validate_consistency(self) -> "TaskBase":
        if self.start_date and self.start_date > self.deadline:
            raise ValueError("deadline must be on or after start_date.")
        if self.task_code and self.task_code in {d.upper() for d in self.dependencies}:
            raise ValueError("A task cannot depend on itself.")
        if self.status == "completed" and self.progress < 100:
            self.progress = 100
        return self


class TaskCreate(TaskBase):
    """Payload to create a single task inside a project."""

    project_id: str


class TaskUpdate(BaseModel):
    """Partial payload to update an existing task."""

    task_code: str | None = Field(default=None, max_length=40)
    title: str | None = Field(default=None, min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=2000)
    status: TaskStatus | None = None
    priority: TaskPriority | None = None
    assignee: str | None = Field(default=None, max_length=100)
    start_date: date | None = None
    deadline: date | None = None
    planned_hours: float | None = Field(default=None, ge=0, le=10000)
    progress: int | None = Field(default=None, ge=0, le=100)
    dependencies: list[str] | None = None

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Task title must be at least 2 characters.")
        return cleaned

    @field_validator("task_code")
    @classmethod
    def clean_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        return cleaned or None

    @field_validator("assignee")
    @classmethod
    def clean_assignee(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or "Unassigned"

    @field_validator("dependencies")
    @classmethod
    def clean_dependencies(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        seen: set[str] = set()
        cleaned_list: list[str] = []
        for item in value:
            token = item.strip()
            if token and token not in seen:
                seen.add(token)
                cleaned_list.append(token)
        return cleaned_list


class TaskResponse(BaseModel):
    """Serialized task including computed overdue and schedule indicators."""

    id: str
    owner_id: str
    project_id: str
    project_name: str = ""
    task_code: str
    title: str
    description: str
    status: TaskStatus
    priority: TaskPriority
    assignee: str
    start_date: date | None = None
    deadline: date
    planned_hours: float
    progress: int
    dependencies: list[str]
    dependency_count: int
    is_overdue: bool
    days_remaining: int
    created_at: datetime
    updated_at: datetime


class CSVRowError(BaseModel):
    """Validation error reported for a specific CSV row."""

    row: int
    field: str
    message: str


class CSVUploadResponse(BaseModel):
    """Summary returned after validating and inserting CSV tasks."""

    project_id: str
    total_rows: int
    inserted_count: int
    skipped_count: int
    errors: list[CSVRowError]
    tasks: list[TaskResponse]
