"""Pydantic schemas for project CRUD and summary responses."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ProjectStatus = Literal["planning", "active", "on_hold", "completed"]


class ProjectBase(BaseModel):
    """Shared validated project attributes."""

    name: str = Field(min_length=2, max_length=120)
    description: str = Field(default="", max_length=2000)
    status: ProjectStatus = "active"
    start_date: date | None = None
    target_end_date: date | None = None
    budget: float | None = Field(default=None, ge=0)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Project name must be at least 2 characters.")
        return cleaned

    @field_validator("description")
    @classmethod
    def clean_description(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_dates(self) -> "ProjectBase":
        if self.start_date and self.target_end_date and self.start_date > self.target_end_date:
            raise ValueError("target_end_date must be on or after start_date.")
        return self


class ProjectCreate(ProjectBase):
    """Payload to create a project."""


class ProjectUpdate(BaseModel):
    """Partial payload to update an existing project."""

    name: str | None = Field(default=None, min_length=2, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    status: ProjectStatus | None = None
    start_date: date | None = None
    target_end_date: date | None = None
    budget: float | None = Field(default=None, ge=0)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Project name must be at least 2 characters.")
        return cleaned

    @field_validator("description")
    @classmethod
    def clean_description(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None

    @model_validator(mode="after")
    def validate_dates(self) -> "ProjectUpdate":
        if self.start_date and self.target_end_date and self.start_date > self.target_end_date:
            raise ValueError("target_end_date must be on or after start_date.")
        return self


class ProjectResponse(BaseModel):
    """Serialized project returned to the client with live task rollup metrics."""

    id: str
    owner_id: str
    name: str
    description: str
    status: ProjectStatus
    start_date: date | None = None
    target_end_date: date | None = None
    budget: float | None = None
    task_count: int = 0
    completed_tasks: int = 0
    overdue_tasks: int = 0
    avg_progress: float = 0.0
    created_at: datetime
    updated_at: datetime
