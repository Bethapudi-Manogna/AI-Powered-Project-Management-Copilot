"""CSV validation and parsing utilities for batch task ingestion."""

import csv
import io
import re
from datetime import date
from typing import Any

from pydantic import ValidationError

from app.tasks.schemas import CSVRowError, TaskBase

MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB
REQUIRED_COLUMNS = {"title", "deadline"}

HEADER_ALIASES = {
    "code": "task_code",
    "task_id": "task_code",
    "due_date": "deadline",
    "end_date": "deadline",
    "hours": "planned_hours",
    "estimated_hours": "planned_hours",
    "owner": "assignee",
    "depends_on": "dependencies",
}

CSV_TEMPLATE_CONTENT = (
    "task_code,title,description,status,priority,assignee,start_date,deadline,planned_hours,progress,dependencies\n"
    "TASK-101,Define Project Scope,Finalize requirements and milestones,completed,high,Alice,2026-12-01,2026-12-05,12,100,\n"
    "TASK-102,Design MongoDB Schema,Model projects and task collections,in_progress,critical,Bob,2026-12-04,2026-12-12,16,60,TASK-101\n"
    "TASK-103,Implement CSV Validator,Add row-level error reporting,todo,medium,Carol,2026-12-06,2026-12-15,10,0,TASK-102\n"
)


def _normalize_header(raw: str) -> str:
    normalized = re.sub(r"[\s\-]+", "_", raw.strip().lower())
    return HEADER_ALIASES.get(normalized, normalized)


def _parse_dependencies(raw_value: str) -> list[str]:
    if not raw_value or not raw_value.strip():
        return []
    return [part.strip() for part in re.split(r"[;|,]", raw_value) if part.strip()]


def _parse_int(raw_value: str, default: int) -> int:
    text = raw_value.strip()
    if text == "":
        return default
    return int(float(text)) if text.endswith(".0") else int(text)


def _parse_float(raw_value: str, default: float) -> float:
    text = raw_value.strip()
    if text == "":
        return default
    return float(text)


def parse_tasks_csv(raw_bytes: bytes) -> tuple[list[TaskBase], list[CSVRowError], int]:
    """Parse and validate CSV task rows.

    Returns (valid_tasks, errors, total_data_rows).
    """
    if len(raw_bytes) == 0:
        return [], [CSVRowError(row=0, field="file", message="Uploaded CSV file is empty.")], 0

    if len(raw_bytes) > MAX_CSV_BYTES:
        return (
            [],
            [CSVRowError(row=0, field="file", message="CSV exceeds 5 MB size limit.")],
            0,
        )

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return (
            [],
            [CSVRowError(row=0, field="file", message="CSV must be UTF-8 encoded.")],
            0,
        )

    stream = io.StringIO(decoded)
    reader = csv.DictReader(stream)
    if not reader.fieldnames:
        return [], [CSVRowError(row=0, field="header", message="CSV header row is missing.")], 0

    normalized_fields = [_normalize_header(name) for name in reader.fieldnames]
    missing_cols = sorted(REQUIRED_COLUMNS - set(normalized_fields))
    if missing_cols:
        return (
            [],
            [
                CSVRowError(
                    row=1,
                    field="header",
                    message=f"Missing required column(s): {', '.join(missing_cols)}",
                )
            ],
            0,
        )

    valid_tasks: list[TaskBase] = []
    errors: list[CSVRowError] = []
    seen_codes: set[str] = set()
    total_rows = 0

    for row_idx, raw_row in enumerate(reader, start=2):
        normalized_row: dict[str, str] = {}
        for orig_key, norm_key in zip(reader.fieldnames, normalized_fields):
            val = raw_row.get(orig_key)
            normalized_row[norm_key] = val.strip() if isinstance(val, str) else ""

        if all(v == "" for v in normalized_row.values()):
            continue

        total_rows += 1
        row_errors_before = len(errors)

        start_date_val: date | None = None
        if normalized_row.get("start_date"):
            try:
                start_date_val = date.fromisoformat(normalized_row["start_date"])
            except ValueError:
                errors.append(
                    CSVRowError(
                        row=row_idx,
                        field="start_date",
                        message="Invalid start_date; expected YYYY-MM-DD.",
                    )
                )

        deadline_val: date | None = None
        if not normalized_row.get("deadline"):
            errors.append(
                CSVRowError(row=row_idx, field="deadline", message="deadline is required.")
            )
        else:
            try:
                deadline_val = date.fromisoformat(normalized_row["deadline"])
            except ValueError:
                errors.append(
                    CSVRowError(
                        row=row_idx,
                        field="deadline",
                        message="Invalid deadline; expected YYYY-MM-DD.",
                    )
                )

        try:
            planned_hours_val = _parse_float(normalized_row.get("planned_hours", ""), 8.0)
        except ValueError:
            errors.append(
                CSVRowError(
                    row=row_idx,
                    field="planned_hours",
                    message="planned_hours must be a valid number.",
                )
            )
            planned_hours_val = 8.0

        try:
            progress_val = _parse_int(normalized_row.get("progress", ""), 0)
        except ValueError:
            errors.append(
                CSVRowError(
                    row=row_idx,
                    field="progress",
                    message="progress must be an integer between 0 and 100.",
                )
            )
            progress_val = 0

        if len(errors) > row_errors_before or deadline_val is None:
            continue

        raw_status = (normalized_row.get("status") or "todo").lower().replace(" ", "_")
        raw_priority = (normalized_row.get("priority") or "medium").lower()
        raw_code = normalized_row.get("task_code") or None
        if raw_code:
            upper_code = raw_code.upper()
            if upper_code in seen_codes:
                errors.append(
                    CSVRowError(
                        row=row_idx,
                        field="task_code",
                        message=f"Duplicate task_code '{upper_code}' in CSV.",
                    )
                )
                continue
            seen_codes.add(upper_code)

        candidate: dict[str, Any] = {
            "task_code": raw_code,
            "title": normalized_row.get("title", ""),
            "description": normalized_row.get("description", ""),
            "status": raw_status,
            "priority": raw_priority,
            "assignee": normalized_row.get("assignee") or "Unassigned",
            "start_date": start_date_val,
            "deadline": deadline_val,
            "planned_hours": planned_hours_val,
            "progress": progress_val,
            "dependencies": _parse_dependencies(normalized_row.get("dependencies", "")),
        }

        try:
            validated = TaskBase(**candidate)
            valid_tasks.append(validated)
        except ValidationError as exc:
            for err in exc.errors():
                field_loc = ".".join(str(part) for part in err.get("loc", [])) or "row"
                errors.append(
                    CSVRowError(row=row_idx, field=field_loc, message=err["msg"])
                )

    if total_rows == 0 and not errors:
        errors.append(
            CSVRowError(row=0, field="file", message="CSV contains headers but no task rows.")
        )

    return valid_tasks, errors, total_rows
