"""ML model loader, real-time effort-overrun prediction (v2), and SHAP attribution service."""

from datetime import date
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
import joblib
import numpy as np
import pandas as pd
import shap

from app.core.utils import utc_today
from app.ml.features import (
    APP_PRIORITY_MAP,
    DEFAULT_PRIOR_OVERRUN_RATE,
    FEATURE_LABELS,
    FEATURE_NAMES_V2,
    build_v2_feature_dict,
    classify_risk_tier,
    extract_features_from_task_doc,
)
from app.ml.schemas import (
    ModelBenchmarkSummary,
    ProjectRiskAssessment,
    ShapFeatureContribution,
    TaskRiskPrediction,
    WhatIfPredictionRequest,
    WhatIfPredictionResponse,
)
from app.xai.recommendations import (
    generate_project_recommendations,
    generate_task_recommendations,
)

BACKEND_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = BACKEND_DIR.parent
def summarize_project_risk(task_predictions: list[TaskRiskPrediction]) -> dict[str, Any]:
    """Compute composite open-task project effort-overrun metrics cleanly across routers."""
    open_preds = [p for p in task_predictions if p.status != "completed"]
    overdue_count = sum(1 for p in open_preds if p.is_overdue)
    high_count = sum(1 for p in open_preds if p.risk_level == "High")
    crit_count = sum(1 for p in open_preds if p.risk_level == "Critical")
    if open_preds:
        probs = [p.effort_overrun_probability for p in open_preds]
        mean_prob = round(float(np.mean(probs)), 4)
        max_prob = round(float(np.max(probs)), 4)
        proj_score = round(0.5 * mean_prob + 0.5 * max_prob, 4)
    else:
        mean_prob = 0.0
        max_prob = 0.0
        proj_score = 0.0
    return {
        "open_preds": open_preds,
        "open_tasks": len(open_preds),
        "overdue_tasks": overdue_count,
        "high_risk_tasks": high_count,
        "critical_risk_tasks": crit_count,
        "mean_open_overrun_probability": mean_prob,
        "max_open_overrun_probability": max_prob,
        "project_risk_score": proj_score,
        "project_risk_level": classify_risk_tier(proj_score),
    }


DEFAULT_BUNDLE_PATH = BACKEND_DIR / "ml_artifacts" / "effort_overrun_v2_bundle.joblib"
DEFAULT_METRICS_PATH = ROOT_DIR / "research" / "evaluation" / "phase4_improved_metrics.json"


class EffortOverrunPredictor:
    """Loads the validated Phase 4 v2 model bundle and computes SHAP explanations."""

    def __init__(self, bundle: dict[str, Any], metrics_report: dict[str, Any] | None = None) -> None:
        self.bundle = bundle
        self.model_name: str = bundle["model_name"]
        self.pipeline = bundle["pipeline"]
        self.base_pipeline = bundle.get("base_pipeline_for_shap", self.pipeline)
        self.nlp_text_pipeline = bundle.get("nlp_text_pipeline")
        self.prior_overrun_rate: float = float(
            bundle.get("prior_overrun_rate", DEFAULT_PRIOR_OVERRUN_RATE)
        )
        self.decision_threshold: float = float(bundle.get("decision_threshold", 0.5))
        self.feature_names: list[str] = bundle.get("feature_names", FEATURE_NAMES_V2)
        self.feature_labels: dict[str, str] = bundle.get("feature_labels", FEATURE_LABELS)
        self.risk_thresholds: dict[str, float] = bundle["risk_thresholds"]
        self.metrics_report = metrics_report

        imputer = self.base_pipeline.named_steps["imputer"]
        clf = self.base_pipeline.named_steps["clf"]
        self._imputer = imputer

        if self.model_name == "LogisticRegression":
            scaler = self.base_pipeline.named_steps["scaler"]
            self._scaler = scaler
            bg_scaled = scaler.transform(bundle["shap_background_imputed"])
            self._explainer = shap.LinearExplainer(clf, bg_scaled)
        else:
            self._scaler = None
            self._explainer = shap.TreeExplainer(clf)

    def _predict_single(self, feat_dict: dict[str, float]) -> tuple[float, str, list[ShapFeatureContribution]]:
        X_df = pd.DataFrame([feat_dict], columns=self.feature_names)
        prob = float(self.pipeline.predict_proba(X_df)[0, 1])
        risk_level = classify_risk_tier(prob)

        X_imp = self._imputer.transform(X_df)
        if self._scaler is not None:
            X_exp = self._scaler.transform(X_imp)
            raw_sv = self._explainer.shap_values(X_exp)
            sv = np.asarray(raw_sv)[0]
        else:
            X_exp_df = pd.DataFrame(X_imp, columns=self.feature_names)
            raw_sv = self._explainer.shap_values(X_exp_df)
            arr = np.asarray(raw_sv)
            sv = arr[0, :, 1] if arr.ndim == 3 else arr[0]

        contributions: list[ShapFeatureContribution] = []
        for fname, shap_val in zip(self.feature_names, sv):
            s_val = float(shap_val)
            direction = (
                "increases_risk"
                if s_val > 1e-6
                else ("decreases_risk" if s_val < -1e-6 else "neutral")
            )
            contributions.append(
                ShapFeatureContribution(
                    feature=fname,
                    label=self.feature_labels.get(fname, fname),
                    value=round(float(feat_dict[fname]), 4),
                    shap_value=round(s_val, 5),
                    direction=direction,
                )
            )
        contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)
        return round(prob, 4), risk_level, contributions

    def predict_task(
        self,
        task_doc: dict[str, Any],
        project_name: str,
        *,
        project_tasks: list[dict[str, Any]] | None = None,
        today: date | None = None,
    ) -> TaskRiskPrediction:
        """Predict effort overrun probability, SHAP contributions, and recommendations for a task."""
        ref_today = today or utc_today()
        deadline_date = date.fromisoformat(task_doc["deadline"])
        days_remaining = (deadline_date - ref_today).days
        task_status = task_doc.get("status", "todo")
        is_overdue = deadline_date < ref_today and task_status != "completed"

        feat_dict = extract_features_from_task_doc(
            task_doc,
            project_tasks=project_tasks,
            nlp_text_pipeline=self.nlp_text_pipeline,
            prior_overrun_rate=self.prior_overrun_rate,
        )
        prob, risk_level, contribs = self._predict_single(feat_dict)
        recs = generate_task_recommendations(
            probability=prob,
            risk_level=risk_level,
            features_used=feat_dict,
            shap_contributions=contribs,
            is_overdue=is_overdue,
            task_status=task_status,
        )

        return TaskRiskPrediction(
            task_id=str(task_doc["_id"]),
            task_code=task_doc.get("task_code", ""),
            title=task_doc["title"],
            project_id=task_doc["project_id"],
            project_name=project_name,
            status=task_status,
            priority=task_doc.get("priority", "medium"),
            assignee=task_doc.get("assignee", "Unassigned"),
            deadline=deadline_date,
            planned_hours=float(task_doc.get("planned_hours", 8.0)),
            progress=int(task_doc.get("progress", 0)),
            dependency_count=len(task_doc.get("dependencies") or []),
            is_overdue=is_overdue,
            days_remaining=days_remaining,
            effort_overrun_probability=prob,
            risk_level=risk_level,
            model_name=f"{self.model_name} (v2)",
            features_used=feat_dict,
            shap_contributions=contribs,
            recommendations=recs,
        )

    def predict_project(
        self,
        project_doc: dict[str, Any],
        task_docs: list[dict[str, Any]],
    ) -> ProjectRiskAssessment:
        """Assess task-level and project-level effort overrun risk across a project."""
        today = utc_today()
        pid = str(project_doc["_id"])
        pname = project_doc["name"]

        predictions = [
            self.predict_task(t, pname, project_tasks=task_docs, today=today)
            for t in task_docs
        ]
        predictions.sort(key=lambda item: item.effort_overrun_probability, reverse=True)

        summary = summarize_project_risk(predictions)
        proj_recs = generate_project_recommendations(
            task_predictions=predictions,
            project_risk_level=summary["project_risk_level"],
            overdue_tasks=summary["overdue_tasks"],
        )

        return ProjectRiskAssessment(
            project_id=pid,
            project_name=pname,
            total_tasks=len(predictions),
            open_tasks=summary["open_tasks"],
            overdue_tasks=summary["overdue_tasks"],
            high_risk_tasks=summary["high_risk_tasks"],
            critical_risk_tasks=summary["critical_risk_tasks"],
            mean_open_overrun_probability=summary["mean_open_overrun_probability"],
            max_open_overrun_probability=summary["max_open_overrun_probability"],
            project_risk_score=summary["project_risk_score"],
            project_risk_level=summary["project_risk_level"],
            model_name=f"{self.model_name} (v2)",
            risk_thresholds=self.risk_thresholds,
            tasks=predictions,
            project_recommendations=proj_recs,
        )

    def predict_what_if(self, payload: WhatIfPredictionRequest) -> WhatIfPredictionResponse:
        """Predict effort overrun risk and SHAP attributions for hypothetical task attributes."""
        ref_date = payload.start_date or utc_today()
        combined_text = f"{payload.title} {payload.description}".strip()
        tfidf_score = self.prior_overrun_rate
        if self.nlp_text_pipeline is not None and combined_text:
            tfidf_score = float(self.nlp_text_pipeline.predict_proba([combined_text])[0, 1])

        feat_dict = build_v2_feature_dict(
            planned_hours=payload.planned_hours,
            priority_level=APP_PRIORITY_MAP.get(payload.priority, 2),
            dependency_count=payload.dependency_count,
            title=payload.title,
            description=payload.description,
            has_assignee=payload.has_assignee,
            created_dayofweek=ref_date.weekday(),
            created_month=ref_date.month,
            nlp_tfidf_risk_score=tfidf_score,
            hist_proj_resolved_overrun_rate=self.prior_overrun_rate,
            hist_assignee_resolved_overrun_rate=self.prior_overrun_rate,
        )
        prob, risk_level, contribs = self._predict_single(feat_dict)
        recs = generate_task_recommendations(
            probability=prob,
            risk_level=risk_level,
            features_used=feat_dict,
            shap_contributions=contribs,
        )
        return WhatIfPredictionResponse(
            effort_overrun_probability=prob,
            risk_level=risk_level,
            model_name=f"{self.model_name} (v2)",
            features_used=feat_dict,
            shap_contributions=contribs,
            recommendations=recs,
        )

    def get_benchmark_summary(self) -> ModelBenchmarkSummary:
        """Return saved training evaluation metrics, baselines, and global SHAP importance."""
        report = self.metrics_report or {}
        return ModelBenchmarkSummary(
            experiment=report.get(
                "experiment",
                "Phase 4 Improved (v2): Prediction-Time NLP + Causal Historical Features + Calibration",
            ),
            dataset=report.get("dataset", "JOSSE Raw Jira CSVs"),
            target_definition=report.get(
                "target_definition",
                "is_effort_overrun = 1 if Time Spent > Original Estimate else 0",
            ),
            distinction_note=(
                "This model predicts Effort Overrun risk (whether actual effort exceeds planned "
                "effort, trained on real JOSSE Jira issues) because calendar Due Date is missing in "
                "93.25% of inspected Jira records. Calendar deadline overdue status is tracked "
                "separately from task deadlines."
            ),
            selected_model=self.model_name,
            selected_threshold=self.decision_threshold,
            selection_criterion=report.get(
                "selection_criterion",
                "Validation ROC-AUC (tie-breaker: Validation PR-AUC)",
            ),
            risk_thresholds=self.risk_thresholds,
            dataset_summary=self.bundle.get("dataset_summary", {}),
            baselines=self.bundle.get("baselines", {}),
            models=self.bundle.get("all_model_metrics", {}),
            before_vs_after_test=self.bundle.get("before_vs_after_test", {}),
            global_shap_importance=self.bundle.get("global_shap_importance", []),
        )


@lru_cache
def get_predictor() -> EffortOverrunPredictor:
    """Load and cache the trained Phase 4 v2 model bundle."""
    if not DEFAULT_BUNDLE_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained ML v2 model artifact not found. Run train_josse_v2.py first.",
        )
    bundle = joblib.load(DEFAULT_BUNDLE_PATH)
    metrics_report = None
    if DEFAULT_METRICS_PATH.exists():
        metrics_report = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    return EffortOverrunPredictor(bundle=bundle, metrics_report=metrics_report)
