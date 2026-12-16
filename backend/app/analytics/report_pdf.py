"""PDF executive report generator using fpdf2."""

from datetime import datetime, timezone
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _ascii_safe(text: str) -> str:
    """Ensure core PDF fonts render cleanly without unsupported Unicode glyphs."""
    return (
        str(text or "")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )


class ProjectReportPDF(FPDF):
    """Custom header/footer PDF layout for PM Copilot project reports."""

    def header(self) -> None:
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(37, 99, 235)
        self.cell(
            0,
            7,
            "AI-Powered Project Management Copilot - Executive Report",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_draw_color(226, 232, 240)
        self.line(10, 18, 200, 18)
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


def generate_project_report_pdf(
    *,
    scope_title: str,
    user_email: str,
    overview: dict[str, Any],
    task_rows: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
    documents: list[dict[str, Any]],
) -> bytes:
    """Render a multi-section executive project analytics and risk PDF report."""
    pdf = ProjectReportPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Title block
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 9, _ascii_safe(f"Project Report: {scope_title}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(71, 85, 105)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf.cell(
        0,
        5,
        _ascii_safe(f"Generated for: {user_email} | Timestamp: {ts}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(3)

    # KPI Summary
    kpis = overview["kpis"]
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "1. Portfolio & Schedule KPIs", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    kpi_lines = [
        f"Projects: {kpis['total_projects']} ({kpis['active_projects']} active) | Total Tasks: {kpis['total_tasks']}",
        f"Completed: {kpis['completed_tasks']} ({kpis['completion_rate']}%) | Average Progress: {kpis['avg_progress']}%",
        f"Overdue Tasks (Calendar Deadline): {kpis['overdue_tasks']} | Blocked: {kpis['blocked_tasks']} | Planned Hours: {kpis['total_planned_hours']}h",
    ]
    for line in kpi_lines:
        pdf.cell(0, 6, _ascii_safe(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    # Methodological Distinction & Limitations
    lim = overview.get("model_limitations") or {}
    model_name = lim.get("model_name", "LogisticRegression (v2)")
    roc_auc = lim.get("holdout_test_roc_auc", 0.6138)
    pr_auc = lim.get("holdout_test_pr_auc", 0.422)
    fpr = lim.get("holdout_test_fpr", 0.7072)
    disclaimer = lim.get(
        "disclaimer",
        "ML probabilities are advisory risk indicators, not guaranteed outcomes.",
    )
    pdf.set_fill_color(239, 246, 255)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(30, 64, 175)
    pdf.cell(
        0,
        6,
        "Methodological Notice & Model Limitations",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        fill=True,
    )
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(
        0,
        4.5,
        _ascii_safe(
            f"{model_name} (JOSSE Holdout ROC-AUC={roc_auc}, PR-AUC={pr_auc}, FPR={fpr}). {disclaimer}"
        ),
    )
    pdf.ln(3)

    # Risk Distribution & Workload
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "2. ML Effort-Overrun Risk Distribution", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    dist_str = " | ".join(f"{r['label']}: {r['count']}" for r in overview["risk_distribution"])
    pdf.cell(0, 6, _ascii_safe(dist_str), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "3. Assignee Workload Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(52, 6, "Assignee", border=1)
    pdf.cell(24, 6, "Total", border=1)
    pdf.cell(24, 6, "Open", border=1)
    pdf.cell(26, 6, "Overdue", border=1)
    pdf.cell(32, 6, "Planned (h)", border=1)
    pdf.cell(32, 6, "Avg Prog %", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    assignees = overview["workload_by_assignee"]
    for w in assignees[:12]:
        pdf.cell(52, 6, _ascii_safe(w["assignee"][:24]), border=1)
        pdf.cell(24, 6, str(w["total_tasks"]), border=1)
        pdf.cell(24, 6, str(w["open_tasks"]), border=1)
        pdf.cell(26, 6, str(w["overdue_tasks"]), border=1)
        pdf.cell(32, 6, f"{w['planned_hours']:.1f}", border=1)
        pdf.cell(32, 6, f"{w['avg_progress']:.1f}%", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if not assignees:
        pdf.cell(190, 6, "No tasks available.", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    elif len(assignees) > 12:
        pdf.set_font("Helvetica", "I", 8)
        pdf.cell(0, 5, f"Showing top 12 of {len(assignees)} assignees by planned hours.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    # Top Task Risk & SHAP Drivers
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "4. Task Risk Assessment & Top SHAP Drivers", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(62, 6, "Task", border=1)
    pdf.cell(26, 6, "Status", border=1)
    pdf.cell(24, 6, "Deadline", border=1)
    pdf.cell(24, 6, "Overrun %", border=1)
    pdf.cell(20, 6, "Tier", border=1)
    pdf.cell(34, 6, "Top SHAP Driver", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 8)
    for t in task_rows[:18]:
        status_lbl = "OVERDUE" if t["is_overdue"] else t["status"]
        pdf.cell(62, 6, _ascii_safe(t["title"][:30]), border=1)
        pdf.cell(26, 6, _ascii_safe(status_lbl[:12]), border=1)
        pdf.cell(24, 6, str(t["deadline"]), border=1)
        pdf.cell(24, 6, f"{t['effort_overrun_probability']*100:.1f}%", border=1)
        pdf.cell(20, 6, t["risk_level"], border=1)
        pdf.cell(34, 6, _ascii_safe(t["top_shap_driver"][:18]), border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if not task_rows:
        pdf.cell(190, 6, "No tasks available.", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    elif len(task_rows) > 18:
        pdf.set_font("Helvetica", "I", 8)
        pdf.cell(0, 5, f"Showing top 18 of {len(task_rows)} tasks (export CSV for full task rows).", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    # Corrective Recommendations
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "5. Evidence-Based Corrective Recommendations", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    for idx, rec in enumerate(recommendations[:8], start=1):
        pdf.multi_cell(
            0,
            5,
            _ascii_safe(f"{idx}. [{rec['category']}] {rec['title']}: {rec['action']}"),
        )
    if not recommendations:
        pdf.cell(0, 6, "No critical corrective actions flagged.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    # Indexed Documents
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, f"6. Indexed Knowledge Documents ({len(documents)})", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    for doc in documents[:10]:
        pdf.cell(
            0,
            5,
            _ascii_safe(
                f"- {doc['filename']} ({doc.get('page_count', 0)} pages, {doc.get('chunk_count', 0)} chunks)"
            ),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    if not documents:
        pdf.cell(0, 5, "No PDF documents uploaded in this scope.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    elif len(documents) > 10:
        pdf.set_font("Helvetica", "I", 8)
        pdf.cell(0, 5, f"Showing 10 of {len(documents)} indexed documents.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    return bytes(pdf.output())
