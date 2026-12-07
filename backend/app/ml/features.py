"""Shared prediction-time feature engineering and risk-tier definitions.

Both offline training (JOSSE Jira dataset) and online inference (PM Copilot tasks)
use this exact module to guarantee 1:1 feature parity and prevent target leakage.
"""

from datetime import date, datetime, timedelta, timezone
import math
import re
from typing import Any

# Phase 4 original baseline feature list (preserved for backward reference)
FEATURE_NAMES: list[str] = [
    "planned_hours",
    "log_planned_hours",
    "priority_level",
    "dependency_count",
    "title_char_len",
    "title_word_count",
    "description_char_len",
    "description_word_count",
    "has_description",
    "has_assignee",
    "created_dayofweek",
    "created_month",
]

# Phase 4 Improved (v2) feature list: adds prediction-time NLP + causal historical workload/velocity
FEATURE_NAMES_V2: list[str] = [
    "planned_hours",
    "log_planned_hours",
    "priority_level",
    "dependency_count",
    "title_char_len",
    "title_word_count",
    "description_char_len",
    "description_word_count",
    "has_description",
    "has_assignee",
    "created_dayofweek",
    "created_month",
    "nlp_uncertainty_count",
    "nlp_has_code_trace",
    "nlp_question_count",
    "nlp_tfidf_risk_score",
    "hist_proj_open_load_30d",
    "hist_assignee_open_load_30d",
    "hist_proj_resolved_overrun_rate",
    "hist_assignee_resolved_overrun_rate",
    "planned_hours_vs_proj_ratio",
    "hist_proj_prior_count_log",
]

FEATURE_LABELS: dict[str, str] = {
    "planned_hours": "Planned Effort (Hours)",
    "log_planned_hours": "Log Planned Effort",
    "priority_level": "Priority Level (1-4)",
    "dependency_count": "Dependency Count",
    "title_char_len": "Title Length (Chars)",
    "title_word_count": "Title Word Count",
    "description_char_len": "Description Length (Chars)",
    "description_word_count": "Description Word Count",
    "has_description": "Has Description",
    "has_assignee": "Has Assignee",
    "created_dayofweek": "Created Day of Week (0-6)",
    "created_month": "Created Month (1-12)",
    "nlp_uncertainty_count": "NLP Scope/Complexity Cues",
    "nlp_has_code_trace": "NLP Technical/Code Trace",
    "nlp_question_count": "NLP Unresolved Questions",
    "nlp_tfidf_risk_score": "NLP Text Risk Score (TF-IDF)",
    "hist_proj_open_load_30d": "Project 30d Open Load",
    "hist_assignee_open_load_30d": "Assignee 30d Open Load",
    "hist_proj_resolved_overrun_rate": "Project Historical Overrun Rate",
    "hist_assignee_resolved_overrun_rate": "Assignee Historical Overrun Rate",
    "planned_hours_vs_proj_ratio": "Planned Hours vs Project Baseline",
    "hist_proj_prior_count_log": "Log Project Prior Task Count",
}

UNCERTAINTY_PATTERN = re.compile(
    r"\b(investigate|research|refactor|migrate|migration|redesign|complex|intermittent|"
    r"race|deadlock|legacy|unknown|performance|security|upgrade|integration|rewrite|"
    r"regression|compatibility|concurrency|cluster|distributed|tbd|workaround)\b",
    re.IGNORECASE,
)

CODE_TRACE_PATTERN = re.compile(
    r"(\{code\}|exception|stacktrace|nullpointer|traceback|http://|https://|\bselect\b|\(\))",
    re.IGNORECASE,
)

APP_PRIORITY_MAP: dict[str, int] = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}

JIRA_PRIORITY_MAP: dict[str, int] = {
    "trivial": 1,
    "minor": 1,
    "low": 1,
    "major": 2,
    "medium": 2,
    "normal": 2,
    "high": 3,
    "critical": 3,
    "urgent": 4,
    "blocker": 4,
}

RISK_THRESHOLDS: dict[str, float] = {
    "medium": 0.30,
    "high": 0.55,
    "critical": 0.75,
}

DEFAULT_PRIOR_OVERRUN_RATE = 0.2323
DEFAULT_BASELINE_HOURS = 4.0


def classify_risk_tier(probability: float) -> str:
    """Classify effort overrun probability into Low, Medium, High, or Critical."""
    if probability >= RISK_THRESHOLDS["critical"]:
        return "Critical"
    if probability >= RISK_THRESHOLDS["high"]:
        return "High"
    if probability >= RISK_THRESHOLDS["medium"]:
        return "Medium"
    return "Low"


def extract_nlp_structural_features(title: str, description: str) -> dict[str, float]:
    """Extract deterministic prediction-time NLP complexity features from task text."""
    combined = f"{title or ''} {description or ''}".strip()
    return {
        "nlp_uncertainty_count": float(len(UNCERTAINTY_PATTERN.findall(combined))),
        "nlp_has_code_trace": 1.0 if CODE_TRACE_PATTERN.search(combined) else 0.0,
        "nlp_question_count": float(combined.count("?")),
    }


def build_feature_dict(
    *,
    planned_hours: float,
    priority_level: int,
    dependency_count: int,
    title: str,
    description: str,
    has_assignee: bool,
    created_dayofweek: int,
    created_month: int,
) -> dict[str, float]:
    """Build Phase 4 v1 canonical feature dictionary."""
    clean_hours = max(0.0, float(planned_hours))
    clean_title = (title or "").strip()
    clean_desc = (description or "").strip()
    return {
        "planned_hours": clean_hours,
        "log_planned_hours": math.log1p(clean_hours),
        "priority_level": float(max(1, min(4, int(priority_level)))),
        "dependency_count": float(max(0, int(dependency_count))),
        "title_char_len": float(len(clean_title)),
        "title_word_count": float(len(clean_title.split())) if clean_title else 0.0,
        "description_char_len": float(len(clean_desc)),
        "description_word_count": float(len(clean_desc.split())) if clean_desc else 0.0,
        "has_description": 1.0 if len(clean_desc) > 0 else 0.0,
        "has_assignee": 1.0 if has_assignee else 0.0,
        "created_dayofweek": float(max(0, min(6, int(created_dayofweek)))),
        "created_month": float(max(1, min(12, int(created_month)))),
    }


def build_v2_feature_dict(
    *,
    planned_hours: float,
    priority_level: int,
    dependency_count: int,
    title: str,
    description: str,
    has_assignee: bool,
    created_dayofweek: int,
    created_month: int,
    nlp_tfidf_risk_score: float = DEFAULT_PRIOR_OVERRUN_RATE,
    hist_proj_open_load_30d: float = 0.0,
    hist_assignee_open_load_30d: float = 0.0,
    hist_proj_resolved_overrun_rate: float = DEFAULT_PRIOR_OVERRUN_RATE,
    hist_assignee_resolved_overrun_rate: float = DEFAULT_PRIOR_OVERRUN_RATE,
    hist_proj_mean_planned_hours: float = DEFAULT_BASELINE_HOURS,
    hist_proj_prior_count: int = 0,
) -> dict[str, float]:
    """Build Phase 4 v2 feature dictionary matching FEATURE_NAMES_V2."""
    base = build_feature_dict(
        planned_hours=planned_hours,
        priority_level=priority_level,
        dependency_count=dependency_count,
        title=title,
        description=description,
        has_assignee=has_assignee,
        created_dayofweek=created_dayofweek,
        created_month=created_month,
    )
    nlp_feats = extract_nlp_structural_features(title, description)
    baseline_h = max(0.5, float(hist_proj_mean_planned_hours))
    ratio = base["planned_hours"] / baseline_h
    return {
        **base,
        **nlp_feats,
        "nlp_tfidf_risk_score": float(nlp_tfidf_risk_score),
        "hist_proj_open_load_30d": float(max(0.0, hist_proj_open_load_30d)),
        "hist_assignee_open_load_30d": float(max(0.0, hist_assignee_open_load_30d)),
        "hist_proj_resolved_overrun_rate": float(hist_proj_resolved_overrun_rate),
        "hist_assignee_resolved_overrun_rate": float(hist_assignee_resolved_overrun_rate),
        "planned_hours_vs_proj_ratio": float(min(50.0, ratio)),
        "hist_proj_prior_count_log": math.log1p(max(0, int(hist_proj_prior_count))),
    }


def _parse_task_ref_dt(task_doc: dict[str, Any]) -> datetime:
    start_val = task_doc.get("start_date")
    if isinstance(start_val, str) and start_val.strip():
        try:
            d = date.fromisoformat(start_val.strip()[:10])
            return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
        except ValueError:
            pass
    elif isinstance(start_val, datetime):
        return start_val
    elif isinstance(start_val, date):
        return datetime(start_val.year, start_val.month, start_val.day, tzinfo=timezone.utc)

    created_val = task_doc.get("created_at")
    if isinstance(created_val, datetime):
        return created_val if created_val.tzinfo else created_val.replace(tzinfo=timezone.utc)
    if isinstance(created_val, str) and created_val.strip():
        try:
            dt = datetime.fromisoformat(created_val.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime(2026, 1, 1, tzinfo=timezone.utc)


def extract_features_from_task_doc(
    task_doc: dict[str, Any],
    *,
    project_tasks: list[dict[str, Any]] | None = None,
    nlp_text_pipeline: Any | None = None,
    prior_overrun_rate: float = DEFAULT_PRIOR_OVERRUN_RATE,
) -> dict[str, float]:
    """Map a PM Copilot MongoDB task document to FEATURE_NAMES_V2 with causal context."""
    priority_str = str(task_doc.get("priority", "medium")).lower().strip()
    priority_level = APP_PRIORITY_MAP.get(priority_str, 2)

    assignee = str(task_doc.get("assignee", "")).strip()
    has_assignee = bool(assignee) and assignee.lower() != "unassigned"
    ref_dt = _parse_task_ref_dt(task_doc)

    title = str(task_doc.get("title", ""))
    description = str(task_doc.get("description", ""))
    combined_text = f"{title} {description}".strip()

    tfidf_score = prior_overrun_rate
    if nlp_text_pipeline is not None and combined_text:
        tfidf_score = float(nlp_text_pipeline.predict_proba([combined_text])[0, 1])

    proj_open_load = 0
    assignee_open_load = 0
    prior_hours: list[float] = []
    target_id = str(task_doc.get("_id", ""))

    if project_tasks:
        cutoff_30d = ref_dt - timedelta(days=30)
        for other in project_tasks:
            if target_id and str(other.get("_id", "")) == target_id:
                continue
            other_dt = _parse_task_ref_dt(other)
            if other_dt <= ref_dt:
                prior_hours.append(float(other.get("planned_hours", 8.0) or 0.0))
                if other.get("status") != "completed" and other_dt >= cutoff_30d:
                    proj_open_load += 1
                    other_assignee = str(other.get("assignee", "")).strip().lower()
                    if has_assignee and other_assignee == assignee.lower():
                        assignee_open_load += 1

    mean_proj_hours = (
        sum(prior_hours) / len(prior_hours) if prior_hours else DEFAULT_BASELINE_HOURS
    )

    return build_v2_feature_dict(
        planned_hours=float(task_doc.get("planned_hours", 8.0) or 0.0),
        priority_level=priority_level,
        dependency_count=len(task_doc.get("dependencies") or []),
        title=title,
        description=description,
        has_assignee=has_assignee,
        created_dayofweek=ref_dt.weekday(),
        created_month=ref_dt.month,
        nlp_tfidf_risk_score=tfidf_score,
        hist_proj_open_load_30d=float(proj_open_load),
        hist_assignee_open_load_30d=float(assignee_open_load),
        hist_proj_resolved_overrun_rate=prior_overrun_rate,
        hist_assignee_resolved_overrun_rate=prior_overrun_rate,
        hist_proj_mean_planned_hours=mean_proj_hours,
        hist_proj_prior_count=len(prior_hours),
    )
