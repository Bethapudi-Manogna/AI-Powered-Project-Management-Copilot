"""Actionable corrective recommendation engine grounded in SHAP risk drivers."""

from typing import Any

from app.ml.schemas import RecommendationItem, ShapFeatureContribution


def generate_task_recommendations(
    *,
    probability: float,
    risk_level: str,
    features_used: dict[str, float],
    shap_contributions: list[ShapFeatureContribution],
    is_overdue: bool = False,
    task_status: str = "todo",
) -> list[RecommendationItem]:
    """Generate prioritized corrective actions based on positive SHAP risk factors and schedule state."""
    recommendations: list[RecommendationItem] = []
    seen_keys: set[str] = set()

    if is_overdue and task_status != "completed":
        recommendations.append(
            RecommendationItem(
                category="Schedule Control",
                severity="critical",
                title="Task is past its calendar deadline",
                action="Re-baseline the delivery date or de-scope non-essential subtasks immediately.",
                rationale="Calendar deadline has already elapsed while task status remains incomplete.",
            )
        )

    if task_status == "blocked":
        recommendations.append(
            RecommendationItem(
                category="Blocker Resolution",
                severity="high",
                title="Unblock active impediment",
                action="Escalate the blocking dependency in daily standup before assigning more hours.",
                rationale="Task is currently marked as Blocked, preventing execution progress.",
            )
        )

    positive_drivers = [c for c in shap_contributions if c.shap_value > 0]
    for contrib in positive_drivers[:4]:
        feat = contrib.feature
        val = contrib.value

        if feat in {"planned_hours", "log_planned_hours"} and "effort" not in seen_keys:
            seen_keys.add("effort")
            if val >= 16:
                recommendations.append(
                    RecommendationItem(
                        category="Scope Sizing",
                        severity="high" if risk_level in {"High", "Critical"} else "medium",
                        title="Decompose high-effort task into smaller milestones",
                        action=(
                            f"Split this {features_used['planned_hours']:.1f}h task into 2-4 sub-tasks "
                            "(<= 8-12h each) with intermediate verification checkpoints."
                        ),
                        rationale=f"Planned effort increased estimated overrun risk (factor impact +{contrib.shap_value:.3f}).",
                    )
                )
            else:
                recommendations.append(
                    RecommendationItem(
                        category="Estimation Calibration",
                        severity="medium",
                        title="Validate effort estimate against historical baseline",
                        action="Review historical effort for similar tasks and reserve a 15-20% contingency buffer.",
                        rationale=f"Planned effort contributed +{contrib.shap_value:.3f} to estimated overrun risk.",
                    )
                )

        elif feat == "dependency_count" and val >= 1 and "deps" not in seen_keys:
            seen_keys.add("deps")
            recommendations.append(
                RecommendationItem(
                    category="Dependency Management",
                    severity="high",
                    title="De-risk upstream task dependencies",
                    action=(
                        f"Verify completion dates for all {int(val)} linked dependencies and "
                        "decouple parallelizable subtasks where possible."
                    ),
                    rationale=f"Dependency count ({int(val)}) increased estimated overrun risk (factor impact +{contrib.shap_value:.3f}).",
                )
            )

        elif feat == "priority_level" and val >= 3 and "prio" not in seen_keys:
            seen_keys.add("prio")
            recommendations.append(
                RecommendationItem(
                    category="Resource Allocation",
                    severity="high",
                    title="Protect high-priority critical path",
                    action="Assign senior review early and shield the assignee from concurrent low-priority work.",
                    rationale=f"Priority level ({int(val)}/4) contributed +{contrib.shap_value:.3f} to estimated overrun risk.",
                )
            )

        elif feat in {"description_char_len", "description_word_count", "has_description"} and "spec" not in seen_keys:
            seen_keys.add("spec")
            if features_used.get("description_char_len", 0) < 40:
                recommendations.append(
                    RecommendationItem(
                        category="Specification Clarity",
                        severity="medium",
                        title="Add explicit acceptance criteria",
                        action="Expand the task description with clear inputs, edge cases, and definition of done.",
                        rationale=f"Sparse task specification increased estimated overrun risk (factor impact +{contrib.shap_value:.3f}).",
                    )
                )
            else:
                recommendations.append(
                    RecommendationItem(
                        category="Scope Complexity",
                        severity="medium",
                        title="Audit detailed requirements for hidden scope",
                        action="Review long specification text with stakeholders to trim non-essential requirements.",
                        rationale=f"Detailed task specification increased estimated risk (factor impact +{contrib.shap_value:.3f}).",
                    )
                )

        elif feat == "has_assignee" and val == 0 and "assignee" not in seen_keys:
            seen_keys.add("assignee")
            recommendations.append(
                RecommendationItem(
                    category="Ownership",
                    severity="high",
                    title="Assign a dedicated task owner",
                    action="Designate an explicit owner before sprint execution to avoid handoff delays.",
                    rationale=f"Unassigned status increased estimated overrun risk (factor impact +{contrib.shap_value:.3f}).",
                )
            )

        elif feat in {"nlp_tfidf_risk_score", "nlp_uncertainty_count", "nlp_question_count"} and "nlp" not in seen_keys:
            seen_keys.add("nlp")
            recommendations.append(
                RecommendationItem(
                    category="Technical Ambiguity",
                    severity="medium",
                    title="Run a time-boxed discovery spike for complex/ambiguous scope",
                    action="Clarify open questions and isolate investigative/migration unknowns before committing full build hours.",
                    rationale=f"Task title and description complexity cues increased estimated risk (factor impact +{contrib.shap_value:.3f}).",
                )
            )

        elif feat in {"hist_assignee_open_load_30d", "hist_proj_open_load_30d"} and val >= 1 and "workload" not in seen_keys:
            seen_keys.add("workload")
            recommendations.append(
                RecommendationItem(
                    category="Workload Balancing",
                    severity="high" if val >= 3 else "medium",
                    title="Rebalance concurrent sprint workload",
                    action="Limit parallel work-in-progress or redistribute tasks across team members with capacity.",
                    rationale=f"Recent 30-day concurrent open workload ({int(val)}) added +{contrib.shap_value:.3f} to estimated risk.",
                )
            )

        elif feat == "planned_hours_vs_proj_ratio" and val > 1.5 and "ratio" not in seen_keys:
            seen_keys.add("ratio")
            recommendations.append(
                RecommendationItem(
                    category="Relative Sizing",
                    severity="medium",
                    title="Task exceeds typical project baseline size",
                    action="Decompose relative to project average task size and schedule an early checkpoint.",
                    rationale=f"Planned hours are {val:.1f}x the project average task size (factor impact +{contrib.shap_value:.3f}).",
                )
            )

    if not recommendations:
        recommendations.append(
            RecommendationItem(
                category="Monitoring",
                severity="low" if probability < 0.30 else "medium",
                title="Maintain standard milestone tracking",
                action="Continue regular progress check-ins; no dominant structural risk drivers detected.",
                rationale=f"Predicted effort overrun probability is {probability:.1%} ({risk_level}).",
            )
        )

    return recommendations


def generate_project_recommendations(
    *,
    task_predictions: list[Any],
    project_risk_level: str,
    overdue_tasks: int,
) -> list[RecommendationItem]:
    """Generate project-level mitigation actions from aggregated task risk findings."""
    recs: list[RecommendationItem] = []
    open_tasks = [t for t in task_predictions if t.status != "completed"]
    high_or_crit = [t for t in open_tasks if t.risk_level in {"High", "Critical"}]
    unassigned = [t for t in open_tasks if t.features_used.get("has_assignee", 1) == 0]
    dep_heavy = [t for t in open_tasks if t.dependency_count >= 2]

    if overdue_tasks > 0:
        recs.append(
            RecommendationItem(
                category="Schedule Recovery",
                severity="critical",
                title=f"Address {overdue_tasks} overdue open task(s)",
                action="Conduct a schedule triage to re-assign or re-scope overdue deliverables first.",
                rationale="Overdue tasks directly jeopardize downstream project milestones.",
            )
        )

    if high_or_crit:
        recs.append(
            RecommendationItem(
                category="Overrun Mitigation",
                severity="high",
                title=f"Review {len(high_or_crit)} High/Critical effort-overrun task(s)",
                action="Break down top-risk tasks and schedule mid-task technical checkpoints.",
                rationale=f"Project risk tier is {project_risk_level} with {len(high_or_crit)} elevated open tasks.",
            )
        )

    if unassigned:
        recs.append(
            RecommendationItem(
                category="Resource Ownership",
                severity="medium",
                title=f"Assign owners to {len(unassigned)} unassigned task(s)",
                action="Allocate owners to unassigned work items to prevent silent bottlenecks.",
                rationale="Unassigned tasks lack accountability and clear capacity planning.",
            )
        )

    if dep_heavy:
        recs.append(
            RecommendationItem(
                category="Dependency Coordination",
                severity="medium",
                title=f"Coordinate {len(dep_heavy)} multi-dependency task(s)",
                action="Sequence tightly coupled tasks on the critical path and monitor upstream completions.",
                rationale="Tasks with multiple dependencies carry cascading effort/schedule risk.",
            )
        )

    if not recs:
        recs.append(
            RecommendationItem(
                category="Portfolio Health",
                severity="low",
                title="Project risk profile is within nominal bounds",
                action="Continue monitoring task progress and updating effort estimates as scope evolves.",
                rationale=f"Overall project risk level is {project_risk_level}.",
            )
        )

    return recs
