"""ML risk prediction, benchmark, and SHAP explainability API routes."""

from typing import Any

from fastapi import APIRouter, Depends

from app.auth.dependencies import get_current_user
from app.core.database import get_db
from app.core.utils import get_owned_project, get_owned_task
from app.ml.schemas import (
    ModelBenchmarkSummary,
    ProjectRiskAssessment,
    TaskRiskPrediction,
    WhatIfPredictionRequest,
    WhatIfPredictionResponse,
)
from app.ml.service import EffortOverrunPredictor, get_predictor

router = APIRouter(prefix="/ml", tags=["ml-risk-xai"])


@router.get("/benchmark", response_model=ModelBenchmarkSummary)
async def get_model_benchmark(
    current_user: dict[str, Any] = Depends(get_current_user),
    predictor: EffortOverrunPredictor = Depends(get_predictor),
) -> ModelBenchmarkSummary:
    """Return validated model comparison metrics and global SHAP feature importance."""
    _ = current_user
    return predictor.get_benchmark_summary()


@router.get("/projects/{project_id}/risk", response_model=ProjectRiskAssessment)
async def assess_project_risk(
    project_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
    predictor: EffortOverrunPredictor = Depends(get_predictor),
) -> ProjectRiskAssessment:
    """Run effort-overrun ML predictions and SHAP explanations for all tasks in an owned project."""
    owner_id = current_user["id"]
    project = await get_owned_project(db, project_id, owner_id)
    tasks = await db["tasks"].find({"owner_id": owner_id, "project_id": project_id}).to_list(None)
    return predictor.predict_project(project, tasks)


@router.get("/tasks/{task_id}/explain", response_model=TaskRiskPrediction)
async def explain_task_risk(
    task_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
    predictor: EffortOverrunPredictor = Depends(get_predictor),
) -> TaskRiskPrediction:
    """Return effort-overrun prediction, local SHAP values, and corrective actions for a task."""
    owner_id = current_user["id"]
    task = await get_owned_task(db, task_id, owner_id)
    project = await get_owned_project(db, task["project_id"], owner_id)
    project_tasks = await db["tasks"].find({"owner_id": owner_id, "project_id": task["project_id"]}).to_list(None)
    return predictor.predict_task(task, project["name"], project_tasks=project_tasks)


@router.post("/predict-what-if", response_model=WhatIfPredictionResponse)
async def predict_what_if(
    payload: WhatIfPredictionRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    predictor: EffortOverrunPredictor = Depends(get_predictor),
) -> WhatIfPredictionResponse:
    """Simulate effort-overrun risk and SHAP explanations for hypothetical task attributes."""
    _ = current_user
    return predictor.predict_what_if(payload)
