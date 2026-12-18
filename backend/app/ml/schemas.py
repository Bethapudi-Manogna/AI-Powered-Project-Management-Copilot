"""Pydantic schemas for ML effort-overrun predictions, risk tiers, and SHAP XAI."""

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

RiskLevel = Literal["Low", "Medium", "High", "Critical"]


class ShapFeatureContribution(BaseModel):
    feature: str
    label: str
    value: float
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]


class RecommendationItem(BaseModel):
    category: str
    severity: Literal["low", "medium", "high", "critical"]
    title: str
    action: str
    rationale: str


class TaskRiskPrediction(BaseModel):
    task_id: str
    task_code: str
    title: str
    project_id: str
    project_name: str
    status: str
    priority: str
    assignee: str
    deadline: date
    planned_hours: float
    progress: int
    dependency_count: int
    is_overdue: bool
    days_remaining: int
    effort_overrun_probability: float
    risk_level: RiskLevel
    prediction_target: str = "effort_overrun"
    model_name: str
    features_used: dict[str, float]
    shap_contributions: list[ShapFeatureContribution]
    recommendations: list[RecommendationItem]


class ProjectRiskAssessment(BaseModel):
    project_id: str
    project_name: str
    total_tasks: int
    open_tasks: int
    overdue_tasks: int
    high_risk_tasks: int
    critical_risk_tasks: int
    mean_open_overrun_probability: float
    max_open_overrun_probability: float
    project_risk_score: float
    project_risk_level: RiskLevel
    model_name: str
    risk_thresholds: dict[str, float]
    tasks: list[TaskRiskPrediction]
    project_recommendations: list[RecommendationItem]


class WhatIfPredictionRequest(BaseModel):
    title: str = Field(min_length=2, max_length=160)
    description: str = Field(default="", max_length=2000)
    planned_hours: float = Field(default=8.0, ge=0, le=10000)
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    dependency_count: int = Field(default=0, ge=0, le=100)
    has_assignee: bool = True
    start_date: date | None = None


class WhatIfPredictionResponse(BaseModel):
    effort_overrun_probability: float
    risk_level: RiskLevel
    model_name: str
    features_used: dict[str, float]
    shap_contributions: list[ShapFeatureContribution]
    recommendations: list[RecommendationItem]


class ModelBenchmarkSummary(BaseModel):
    experiment: str
    dataset: str
    target_definition: str
    distinction_note: str
    selected_model: str
    selected_threshold: float | None = None
    selection_criterion: str
    risk_thresholds: dict[str, float]
    dataset_summary: dict[str, Any]
    baselines: dict[str, Any] = {}
    models: dict[str, Any]
    before_vs_after_test: dict[str, Any] = {}
    global_shap_importance: list[dict[str, Any]]
