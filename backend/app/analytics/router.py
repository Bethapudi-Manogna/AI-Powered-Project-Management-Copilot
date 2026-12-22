"""Dashboard, advanced analytics, Gantt timeline, and PDF/CSV report export routes."""

import csv
from datetime import date, timedelta
import io
import json
import math
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response, StreamingResponse

from app.analytics.report_pdf import generate_project_report_pdf
from app.analytics.schemas import (
    AnalyticsOverviewResponse,
    CountBreakdownItem,
    DashboardKPIs,
    DashboardSummaryResponse,
    GanttTaskItem,
    OverduePriorityItem,
    OverdueTaskItem,
    ProjectProgressItem,
    UpcomingTaskItem,
    WorkloadItem,
)
from app.auth.dependencies import get_current_user
from app.core.database import get_db
from app.core.utils import compute_task_rollup, get_owned_project, utc_today
from app.ml.service import EffortOverrunPredictor, get_predictor, summarize_project_risk
from app.xai.recommendations import generate_project_recommendations

router = APIRouter(tags=["analytics-reports"])
ROOT_DIR = Path(__file__).resolve().parents[3]


def _load_model_limitations(predictor: EffortOverrunPredictor) -> dict[str, Any]:
    """Build dynamic ML model limitations payload from saved evaluation artifacts."""
    sel_name = predictor.model_name
    sel_metrics = (predictor.bundle.get("all_model_metrics") or {}).get(sel_name, {}).get("test", {})
    roc_auc = round(float(sel_metrics.get("roc_auc", 0.6138)), 4)
    pr_auc = round(float(sel_metrics.get("pr_auc", 0.4220)), 4)
    fpr = round(float(sel_metrics.get("false_positive_rate", 0.7072)), 4)

    ext_path = ROOT_DIR / "research" / "evaluation" / "phase7_external_ml_metrics.json"
    ext_note = ""
    ext_roc = None
    ext_ece = None
    if ext_path.exists():
        try:
            ext_data = json.loads(ext_path.read_text(encoding="utf-8"))
            lr_ext = (ext_data.get("models") or {}).get(sel_name, {})
            if lr_ext:
                ext_roc = lr_ext.get("roc_auc")
                ext_ece = lr_ext.get("ece")
                ext_note = (
                    f" External unseen Apache Jira validation (n=560): "
                    f"ROC-AUC={ext_roc}, ECE={ext_ece}."
                )
        except Exception:
            ext_note = ""

    return {
        "prediction_target": "Effort Overrun (Time Spent > Original Estimate), distinct from calendar deadline delay.",
        "model_name": f"{sel_name} (v2)",
        "holdout_test_roc_auc": roc_auc,
        "holdout_test_pr_auc": pr_auc,
        "holdout_test_fpr": fpr,
        "external_test_roc_auc": ext_roc,
        "external_test_ece": ext_ece,
        "disclaimer": (
            "Predicted effort-overrun probabilities are advisory risk indicators derived from "
            "historical JOSSE Jira data and are not guaranteed outcomes." + ext_note
        ),
    }

STATUS_ORDER = ["todo", "in_progress", "blocked", "completed"]
PRIORITY_ORDER = ["low", "medium", "high", "critical"]
RISK_ORDER = ["Low", "Medium", "High", "Critical"]


def _infer_task_start(task: dict[str, Any], deadline_date: date) -> date:
    """Resolve task start_date or infer planning start from created_at / planned_hours."""
    if task.get("start_date"):
        try:
            return date.fromisoformat(str(task["start_date"])[:10])
        except ValueError:
            pass
    planned_days = max(1, math.ceil(float(task.get("planned_hours", 8.0) or 8.0) / 8.0))
    inferred = deadline_date - timedelta(days=planned_days)
    if task.get("created_at") and hasattr(task["created_at"], "date"):
        created_d = task["created_at"].date()
        return created_d if created_d <= deadline_date else inferred
    return inferred


async def _load_scoped_projects_and_tasks(
    db: Any,
    owner_id: str,
    project_id: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str], str]:
    projects = await db["projects"].find({"owner_id": owner_id}).sort("updated_at", -1).to_list(None)
    project_names = {str(p["_id"]): p["name"] for p in projects}
    if project_id:
        selected = await get_owned_project(db, project_id, owner_id)
        projects_scope = [selected]
        tasks = await db["tasks"].find({"owner_id": owner_id, "project_id": project_id}).to_list(None)
        scope_title = selected["name"]
    else:
        projects_scope = projects
        tasks = await db["tasks"].find({"owner_id": owner_id}).to_list(None)
        scope_title = "All Projects Portfolio"
    return projects_scope, tasks, project_names, scope_title


@router.get("/dashboard/summary", response_model=DashboardSummaryResponse)
async def get_dashboard_summary(
    project_id: str | None = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> DashboardSummaryResponse:
    """Compute live dashboard KPIs, breakdowns, and overdue task indicators."""
    owner_id = current_user["id"]
    projects_for_scope, tasks, project_names, _ = await _load_scoped_projects_and_tasks(
        db, owner_id, project_id
    )
    today = utc_today()

    status_counts = {key: 0 for key in STATUS_ORDER}
    priority_counts = {key: 0 for key in PRIORITY_ORDER}
    tasks_by_project: dict[str, list[dict[str, Any]]] = {}

    overdue_items: list[OverdueTaskItem] = []
    upcoming_items: list[UpcomingTaskItem] = []
    progress_sum = 0
    planned_hours_sum = 0.0
    due_soon_count = 0

    for task in tasks:
        pid = task["project_id"]
        tasks_by_project.setdefault(pid, []).append(task)

        t_status = task.get("status", "todo")
        t_priority = task.get("priority", "medium")
        status_counts[t_status] = status_counts.get(t_status, 0) + 1
        priority_counts[t_priority] = priority_counts.get(t_priority, 0) + 1

        progress = int(task.get("progress", 0))
        progress_sum += progress
        planned_hours_sum += float(task.get("planned_hours", 0.0) or 0.0)
        deadline_date = date.fromisoformat(task["deadline"])
        days_remaining = (deadline_date - today).days

        if t_status != "completed":
            if days_remaining < 0:
                overdue_items.append(
                    OverdueTaskItem(
                        id=str(task["_id"]),
                        project_id=pid,
                        project_name=project_names.get(pid, ""),
                        task_code=task.get("task_code", ""),
                        title=task["title"],
                        assignee=task.get("assignee", "Unassigned"),
                        priority=t_priority,
                        status=t_status,
                        deadline=deadline_date,
                        days_overdue=abs(days_remaining),
                        progress=progress,
                    )
                )
            elif days_remaining <= 14:
                if days_remaining <= 3:
                    due_soon_count += 1
                upcoming_items.append(
                    UpcomingTaskItem(
                        id=str(task["_id"]),
                        project_id=pid,
                        project_name=project_names.get(pid, ""),
                        task_code=task.get("task_code", ""),
                        title=task["title"],
                        assignee=task.get("assignee", "Unassigned"),
                        priority=t_priority,
                        deadline=deadline_date,
                        days_remaining=days_remaining,
                        progress=progress,
                    )
                )

    overdue_items.sort(key=lambda item: item.days_overdue, reverse=True)
    upcoming_items.sort(key=lambda item: item.days_remaining)

    project_progress: list[ProjectProgressItem] = []
    for proj in projects_for_scope:
        pid = str(proj["_id"])
        p_tasks = tasks_by_project.get(pid, [])
        p_roll = compute_task_rollup(p_tasks, today)
        project_progress.append(
            ProjectProgressItem(
                project_id=pid,
                name=proj["name"],
                status=proj.get("status", "active"),
                total_tasks=p_roll["task_count"],
                completed_tasks=p_roll["completed_tasks"],
                overdue_tasks=p_roll["overdue_tasks"],
                avg_progress=p_roll["avg_progress"],
                planned_hours=p_roll["planned_hours"],
            )
        )

    total_tasks = len(tasks)
    completed_tasks = status_counts["completed"]
    kpis = DashboardKPIs(
        total_projects=len(projects_for_scope),
        active_projects=sum(1 for p in projects_for_scope if p.get("status") == "active"),
        total_tasks=total_tasks,
        open_tasks=total_tasks - completed_tasks,
        completed_tasks=completed_tasks,
        in_progress_tasks=status_counts["in_progress"],
        blocked_tasks=status_counts["blocked"],
        overdue_tasks=len(overdue_items),
        due_soon_tasks=due_soon_count,
        completion_rate=round((completed_tasks / total_tasks) * 100, 1) if total_tasks else 0.0,
        avg_progress=round(progress_sum / total_tasks, 1) if total_tasks else 0.0,
        total_planned_hours=round(planned_hours_sum, 1),
    )

    return DashboardSummaryResponse(
        kpis=kpis,
        status_breakdown=[CountBreakdownItem(label=k, count=status_counts[k]) for k in STATUS_ORDER],
        priority_breakdown=[
            CountBreakdownItem(label=k, count=priority_counts[k]) for k in PRIORITY_ORDER
        ],
        project_progress=project_progress,
        overdue_task_list=overdue_items[:15],
        upcoming_deadlines=upcoming_items[:10],
    )


def _build_overview_and_predictions(
    *,
    projects_scope: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    project_names: dict[str, str],
    predictor: EffortOverrunPredictor,
) -> tuple[AnalyticsOverviewResponse, list[Any], list[dict[str, Any]]]:
    today = utc_today()
    status_counts = {k: 0 for k in STATUS_ORDER}
    priority_counts = {k: 0 for k in PRIORITY_ORDER}
    risk_counts = {k: 0 for k in RISK_ORDER}
    open_risk_counts = {k: 0 for k in RISK_ORDER}
    overdue_prio = {k: {"overdue": 0, "on_track": 0} for k in PRIORITY_ORDER}
    workload_map: dict[str, dict[str, Any]] = {}
    tasks_by_proj: dict[str, list[dict[str, Any]]] = {}

    for t in tasks:
        tasks_by_proj.setdefault(t["project_id"], []).append(t)

    all_preds = []
    gantt_items: list[GanttTaskItem] = []
    pdf_task_rows: list[dict[str, Any]] = []
    progress_sum = 0
    planned_sum = 0.0
    overdue_total = 0
    due_soon_total = 0

    for t in tasks:
        pid = t["project_id"]
        pname = project_names.get(pid, "")
        pred = predictor.predict_task(t, pname, project_tasks=tasks_by_proj.get(pid, []), today=today)
        all_preds.append(pred)

        t_status = t.get("status", "todo")
        t_prio = t.get("priority", "medium")
        status_counts[t_status] = status_counts.get(t_status, 0) + 1
        priority_counts[t_prio] = priority_counts.get(t_prio, 0) + 1
        risk_counts[pred.risk_level] = risk_counts.get(pred.risk_level, 0) + 1
        if t_status != "completed":
            open_risk_counts[pred.risk_level] = open_risk_counts.get(pred.risk_level, 0) + 1

        prog = int(t.get("progress", 0))
        hrs = float(t.get("planned_hours", 0.0) or 0.0)
        progress_sum += prog
        planned_sum += hrs

        if pred.is_overdue:
            overdue_total += 1
            overdue_prio[t_prio]["overdue"] += 1
        else:
            overdue_prio[t_prio]["on_track"] += 1
            if t_status != "completed" and 0 <= pred.days_remaining <= 3:
                due_soon_total += 1

        assignee = t.get("assignee", "Unassigned") or "Unassigned"
        w = workload_map.setdefault(
            assignee,
            {
                "assignee": assignee,
                "total_tasks": 0,
                "open_tasks": 0,
                "completed_tasks": 0,
                "overdue_tasks": 0,
                "planned_hours": 0.0,
                "progress_sum": 0,
            },
        )
        w["total_tasks"] += 1
        if t_status == "completed":
            w["completed_tasks"] += 1
        else:
            w["open_tasks"] += 1
        if pred.is_overdue:
            w["overdue_tasks"] += 1
        w["planned_hours"] += hrs
        w["progress_sum"] += prog

        start_d = _infer_task_start(t, pred.deadline)
        dur = max(1, (pred.deadline - start_d).days + 1)
        gantt_items.append(
            GanttTaskItem(
                task_id=pred.task_id,
                task_code=pred.task_code,
                title=pred.title,
                project_id=pid,
                project_name=pname,
                assignee=assignee,
                status=t_status,
                priority=t_prio,
                start_date=start_d,
                deadline=pred.deadline,
                duration_days=dur,
                progress=prog,
                is_overdue=pred.is_overdue,
                risk_level=pred.risk_level,
                effort_overrun_probability=pred.effort_overrun_probability,
                dependencies=list(t.get("dependencies") or []),
            )
        )
        top_drv = pred.shap_contributions[0].label if pred.shap_contributions else "—"
        pdf_task_rows.append(
            {
                "task_code": pred.task_code,
                "title": pred.title,
                "project_name": pname,
                "assignee": assignee,
                "status": t_status,
                "priority": t_prio,
                "deadline": pred.deadline.isoformat(),
                "planned_hours": hrs,
                "progress": prog,
                "is_overdue": pred.is_overdue,
                "days_remaining": pred.days_remaining,
                "effort_overrun_probability": pred.effort_overrun_probability,
                "risk_level": pred.risk_level,
                "top_shap_driver": top_drv,
                "top_recommendation": pred.recommendations[0].action if pred.recommendations else "",
            }
        )

    gantt_items.sort(key=lambda g: (g.start_date, g.deadline))
    pdf_task_rows.sort(
        key=lambda r: (r["status"] == "completed", -r["effort_overrun_probability"])
    )

    workload_list = [
        WorkloadItem(
            assignee=w["assignee"],
            total_tasks=w["total_tasks"],
            open_tasks=w["open_tasks"],
            completed_tasks=w["completed_tasks"],
            overdue_tasks=w["overdue_tasks"],
            planned_hours=round(w["planned_hours"], 1),
            avg_progress=round(w["progress_sum"] / w["total_tasks"], 1) if w["total_tasks"] else 0.0,
        )
        for w in sorted(workload_map.values(), key=lambda x: x["planned_hours"], reverse=True)
    ]

    proj_prog = []
    for p in projects_scope:
        pid = str(p["_id"])
        pt = tasks_by_proj.get(pid, [])
        p_roll = compute_task_rollup(pt, today)
        proj_prog.append(
            ProjectProgressItem(
                project_id=pid,
                name=p["name"],
                status=p.get("status", "active"),
                total_tasks=p_roll["task_count"],
                completed_tasks=p_roll["completed_tasks"],
                overdue_tasks=p_roll["overdue_tasks"],
                avg_progress=p_roll["avg_progress"],
                planned_hours=p_roll["planned_hours"],
            )
        )

    total_tasks = len(tasks)
    completed_tasks = status_counts["completed"]
    kpis = DashboardKPIs(
        total_projects=len(projects_scope),
        active_projects=sum(1 for p in projects_scope if p.get("status") == "active"),
        total_tasks=total_tasks,
        open_tasks=total_tasks - completed_tasks,
        completed_tasks=completed_tasks,
        in_progress_tasks=status_counts["in_progress"],
        blocked_tasks=status_counts["blocked"],
        overdue_tasks=overdue_total,
        due_soon_tasks=due_soon_total,
        completion_rate=round((completed_tasks / total_tasks) * 100, 1) if total_tasks else 0.0,
        avg_progress=round(progress_sum / total_tasks, 1) if total_tasks else 0.0,
        total_planned_hours=round(planned_sum, 1),
    )

    overview = AnalyticsOverviewResponse(
        kpis=kpis,
        status_breakdown=[CountBreakdownItem(label=k, count=status_counts[k]) for k in STATUS_ORDER],
        priority_breakdown=[CountBreakdownItem(label=k, count=priority_counts[k]) for k in PRIORITY_ORDER],
        risk_distribution=[CountBreakdownItem(label=k, count=risk_counts[k]) for k in RISK_ORDER],
        open_risk_distribution=[
            CountBreakdownItem(label=k, count=open_risk_counts[k]) for k in RISK_ORDER
        ],
        overdue_by_priority=[
            OverduePriorityItem(
                priority=k,
                overdue_count=overdue_prio[k]["overdue"],
                on_track_count=overdue_prio[k]["on_track"],
            )
            for k in PRIORITY_ORDER
        ],
        workload_by_assignee=workload_list,
        project_progress=proj_prog,
        gantt_timeline=gantt_items,
        model_limitations=_load_model_limitations(predictor),
    )
    return overview, all_preds, pdf_task_rows


@router.get("/analytics/overview", response_model=AnalyticsOverviewResponse)
async def get_analytics_overview(
    project_id: str | None = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
    predictor: EffortOverrunPredictor = Depends(get_predictor),
) -> AnalyticsOverviewResponse:
    """Return advanced analytics: workload, risk distribution, overdue breakdown, and Gantt timeline."""
    owner_id = current_user["id"]
    projects_scope, tasks, project_names, _ = await _load_scoped_projects_and_tasks(
        db, owner_id, project_id
    )
    overview, _, _ = _build_overview_and_predictions(
        projects_scope=projects_scope,
        tasks=tasks,
        project_names=project_names,
        predictor=predictor,
    )
    return overview


@router.get("/reports/export/csv")
async def export_project_report_csv(
    project_id: str | None = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
    predictor: EffortOverrunPredictor = Depends(get_predictor),
) -> StreamingResponse:
    """Download a CSV project analytics and ML risk report scoped to the authenticated user."""
    owner_id = current_user["id"]
    projects_scope, tasks, project_names, _ = await _load_scoped_projects_and_tasks(
        db, owner_id, project_id
    )
    _, _, pdf_rows = _build_overview_and_predictions(
        projects_scope=projects_scope,
        tasks=tasks,
        project_names=project_names,
        predictor=predictor,
    )

    buffer = io.StringIO()
    fieldnames = [
        "task_code",
        "title",
        "project_name",
        "assignee",
        "status",
        "task_scope",
        "priority",
        "deadline",
        "planned_hours",
        "progress",
        "is_overdue",
        "days_remaining",
        "effort_overrun_probability",
        "risk_level",
        "top_shap_driver",
        "top_recommendation",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in pdf_rows:
        csv_row = dict(row)
        csv_row["task_scope"] = "completed" if row.get("status") == "completed" else "open"
        writer.writerow(csv_row)

    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="pm_copilot_report.csv"'},
    )


@router.get("/reports/export/pdf")
async def export_project_report_pdf(
    project_id: str | None = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
    predictor: EffortOverrunPredictor = Depends(get_predictor),
) -> Response:
    """Download an executive PDF report with KPIs, workload, ML risk, SHAP, and recommendations."""
    owner_id = current_user["id"]
    projects_scope, tasks, project_names, scope_title = await _load_scoped_projects_and_tasks(
        db, owner_id, project_id
    )
    overview, all_preds, pdf_rows = _build_overview_and_predictions(
        projects_scope=projects_scope,
        tasks=tasks,
        project_names=project_names,
        predictor=predictor,
    )

    risk_summary = summarize_project_risk(all_preds)
    recs = [
        r.model_dump()
        for r in generate_project_recommendations(
            task_predictions=all_preds,
            project_risk_level=risk_summary["project_risk_level"],
            overdue_tasks=overview.kpis.overdue_tasks,
        )
    ]

    doc_query: dict[str, Any] = {"owner_id": owner_id}
    if project_id:
        doc_query["project_id"] = project_id
    docs = await db["documents"].find(doc_query).to_list(None)

    pdf_bytes = generate_project_report_pdf(
        scope_title=scope_title,
        user_email=current_user["email"],
        overview=overview.model_dump(),
        task_rows=pdf_rows,
        recommendations=recs,
        documents=docs,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="pm_copilot_report.pdf"'},
    )
