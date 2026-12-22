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
    open_tasks_count = kpis.get("open_tasks", max(0, kpis["total_tasks"] - kpis["completed_tasks"]))
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "1. Portfolio & Schedule KPIs", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    kpi_lines = [
        f"Projects: {kpis['total_projects']} ({kpis['active_projects']} active) | Open Tasks: {open_tasks_count} | Completed: {kpis['completed_tasks']} | Total: {kpis['total_tasks']}",
        f"Completion Rate: {kpis['completion_rate']}% | Average Progress: {kpis['avg_progress']}%",
        f"Overdue Tasks (Calendar Deadline): {kpis['overdue_tasks']} | Blocked: {kpis['blocked_tasks']} | Planned Hours: {kpis['total_planned_hours']}h",
    ]
    for line in kpi_lines:
        pdf.cell(0, 6, _ascii_safe(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    # Methodological Distinction & Limitations
    lim = overview.get("model_limitations") or {}
    disclaimer = lim.get(
        "disclaimer",
        "Effort-overrun risk scores are advisory planning indicators derived from historical project patterns and are not guaranteed outcomes.",
    )
    pdf.set_fill_color(239, 246, 255)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(30, 64, 175)
    pdf.cell(
        0,
        6,
        "Methodological Notice & Prediction Scope",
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
            f"Effort-overrun estimates measure the likelihood of effort exceeding planned hours separately from calendar deadlines. {disclaimer} Active risk distributions exclude completed tasks."
        ),
    )
    pdf.ln(3)

    # Risk Distribution (Open Tasks) & Workload
    active_risk_dist = overview.get("open_risk_distribution") or overview["risk_distribution"]
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        0,
        7,
        f"2. Effort-Overrun Risk Distribution (Open Tasks: {open_tasks_count})",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 10)
    dist_str = " | ".join(f"{r['label']}: {r['count']}" for r in active_risk_dist)
    pdf.cell(0, 6, _ascii_safe(dist_str), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if kpis["completed_tasks"] > 0:
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(
            0,
            5,
            _ascii_safe(f"Excludes {kpis['completed_tasks']} completed task(s) from active overrun risk scoring."),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_text_color(15, 23, 42)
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

    # Top Open Task Risk & Key Drivers
    open_task_rows = [t for t in task_rows if t.get("status") != "completed"]
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "4. Open Task Risk Assessment & Key Drivers", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(62, 6, "Task", border=1)
    pdf.cell(26, 6, "Status", border=1)
    pdf.cell(24, 6, "Deadline", border=1)
    pdf.cell(24, 6, "Overrun %", border=1)
    pdf.cell(20, 6, "Tier", border=1)
    pdf.cell(34, 6, "Top Risk Driver", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 8)
    for t in open_task_rows[:18]:
        status_lbl = "OVERDUE" if t["is_overdue"] else t["status"]
        pdf.cell(62, 6, _ascii_safe(t["title"][:30]), border=1)
        pdf.cell(26, 6, _ascii_safe(status_lbl[:12]), border=1)
        pdf.cell(24, 6, str(t["deadline"]), border=1)
        pdf.cell(24, 6, f"{t['effort_overrun_probability']*100:.1f}%", border=1)
        pdf.cell(20, 6, t["risk_level"], border=1)
        pdf.cell(34, 6, _ascii_safe(t["top_shap_driver"][:18]), border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if not open_task_rows:
        pdf.cell(190, 6, "No open tasks requiring active overrun risk scoring.", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    elif len(open_task_rows) > 18:
        pdf.set_font("Helvetica", "I", 8)
        pdf.cell(0, 5, f"Showing top 18 of {len(open_task_rows)} open tasks (export CSV for all tasks).", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    # Recommended Project Actions
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "5. Recommended Project Actions", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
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

    # Uploaded Project Documents
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, f"6. Project Documents ({len(documents)})", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    for doc in documents[:10]:
        pdf.cell(
            0,
            5,
            _ascii_safe(
                f"- {doc['filename']} ({doc.get('page_count', 0)} pages, {doc.get('chunk_count', 0)} sections)"
            ),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    if not documents:
        pdf.cell(0, 5, "No PDF documents uploaded in this scope.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    elif len(documents) > 10:
        pdf.set_font("Helvetica", "I", 8)
        pdf.cell(0, 5, f"Showing 10 of {len(documents)} project documents.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    return bytes(pdf.output())
