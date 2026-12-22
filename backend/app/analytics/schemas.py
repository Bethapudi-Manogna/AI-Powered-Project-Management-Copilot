"""Pydantic schemas for dashboard statistics, advanced analytics, Gantt, and reports."""

from datetime import date
from typing import Any

from pydantic import BaseModel


class DashboardKPIs(BaseModel):
    total_projects: int
    active_projects: int
    total_tasks: int
    open_tasks: int = 0
    completed_tasks: int
    in_progress_tasks: int
    blocked_tasks: int
    overdue_tasks: int
    due_soon_tasks: int
    completion_rate: float
    avg_progress: float
    total_planned_hours: float = 0.0


class CountBreakdownItem(BaseModel):
    label: str
    count: int


class ProjectProgressItem(BaseModel):
    project_id: str
    name: str
    status: str
    total_tasks: int
    completed_tasks: int
    overdue_tasks: int
    avg_progress: float
    planned_hours: float = 0.0


class OverdueTaskItem(BaseModel):
    id: str
    project_id: str
    project_name: str
    task_code: str
    title: str
    assignee: str
    priority: str
    status: str
    deadline: date
    days_overdue: int
    progress: int


class UpcomingTaskItem(BaseModel):
    id: str
    project_id: str
    project_name: str
    task_code: str
    title: str
    assignee: str
    priority: str
    deadline: date
    days_remaining: int
    progress: int


class DashboardSummaryResponse(BaseModel):
    kpis: DashboardKPIs
    status_breakdown: list[CountBreakdownItem]
    priority_breakdown: list[CountBreakdownItem]
    project_progress: list[ProjectProgressItem]
    overdue_task_list: list[OverdueTaskItem]
    upcoming_deadlines: list[UpcomingTaskItem]


class WorkloadItem(BaseModel):
    assignee: str
    total_tasks: int
    open_tasks: int
    completed_tasks: int
    overdue_tasks: int
    planned_hours: float
    avg_progress: float


class OverduePriorityItem(BaseModel):
    priority: str
    overdue_count: int
    on_track_count: int


class GanttTaskItem(BaseModel):
    task_id: str
    task_code: str
    title: str
    project_id: str
    project_name: str
    assignee: str
    status: str
    priority: str
    start_date: date
    deadline: date
    duration_days: int
    progress: int
    is_overdue: bool
    risk_level: str
    effort_overrun_probability: float
    dependencies: list[str]


class AnalyticsOverviewResponse(BaseModel):
    kpis: DashboardKPIs
    status_breakdown: list[CountBreakdownItem]
    priority_breakdown: list[CountBreakdownItem]
    risk_distribution: list[CountBreakdownItem]
    open_risk_distribution: list[CountBreakdownItem] = []
    overdue_by_priority: list[OverduePriorityItem]
    workload_by_assignee: list[WorkloadItem]
    project_progress: list[ProjectProgressItem]
    gantt_timeline: list[GanttTaskItem]
    model_limitations: dict[str, Any]
