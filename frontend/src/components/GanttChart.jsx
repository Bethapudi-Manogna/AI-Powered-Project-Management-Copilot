import { CalendarRange } from "lucide-react";

function parseIsoDay(isoStr) {
  const [y, m, d] = String(isoStr).slice(0, 10).split("-").map(Number);
  return Date.UTC(y, (m || 1) - 1, d || 1);
}

const MS_PER_DAY = 86400 * 1000;

export function GanttChart({ tasks }) {
  if (!tasks || tasks.length === 0) {
    return (
      <div style={{ color: "#64748b", padding: "1.5rem", textAlign: "center" }}>
        No tasks available in this scope to render the Gantt timeline.
      </div>
    );
  }

  const starts = tasks.map((t) => parseIsoDay(t.start_date));
  const ends = tasks.map((t) => parseIsoDay(t.deadline));
  const minMs = Math.min(...starts);
  const maxMs = Math.max(...ends);
  const totalSpanDays = Math.max(1, Math.round((maxMs - minMs) / MS_PER_DAY) + 1);

  const minLabel = tasks.reduce((acc, t) => (t.start_date < acc ? t.start_date : acc), tasks[0].start_date);
  const maxLabel = tasks.reduce((acc, t) => (t.deadline > acc ? t.deadline : acc), tasks[0].deadline);
  const midDate = new Date(minMs + Math.floor(totalSpanDays / 2) * MS_PER_DAY)
    .toISOString()
    .slice(0, 10);

  return (
    <div>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: "0.75rem",
          flexWrap: "wrap",
          gap: "0.5rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", fontSize: "0.84rem", color: "#475569" }}>
          <CalendarRange size={16} color="#2563eb" />
          <span>
            Timeline Span: <strong>{minLabel}</strong> → <strong>{maxLabel}</strong> ({totalSpanDays} days)
          </span>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", fontSize: "0.75rem", flexWrap: "wrap" }}>
          <span className="badge badge-green">Completed</span>
          <span className="badge badge-blue">On Track</span>
          <span className="badge badge-amber">High/Critical Effort Risk</span>
          <span className="badge badge-red">Overdue</span>
        </div>
      </div>

      <div className="table-wrap">
        <div style={{ minWidth: "700px" }}>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "230px 1fr",
              gap: "0.75rem",
              padding: "0.4rem 0",
              borderBottom: "1px solid #e2e8f0",
              fontSize: "0.75rem",
              color: "#64748b",
              fontWeight: 600,
            }}
          >
            <div>Task / Assignee</div>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span>{minLabel}</span>
              <span>{midDate}</span>
              <span>{maxLabel}</span>
            </div>
          </div>

          {tasks.map((task) => {
            const sMs = parseIsoDay(task.start_date);
            const eMs = parseIsoDay(task.deadline);
            const offsetDays = Math.max(0, Math.round((sMs - minMs) / MS_PER_DAY));
            const lenDays = Math.max(1, Math.round((eMs - sMs) / MS_PER_DAY) + 1);
            const leftPct = (offsetDays / totalSpanDays) * 100;
            const widthPct = Math.max(2.5, (lenDays / totalSpanDays) * 100);

            const barColor = task.is_overdue
              ? "#dc2626"
              : task.status === "completed"
              ? "#16a34a"
              : task.risk_level === "Critical" || task.risk_level === "High"
              ? "#d97706"
              : "#2563eb";

            return (
              <div
                key={task.task_id}
                style={{
                  display: "grid",
                  gridTemplateColumns: "230px 1fr",
                  gap: "0.75rem",
                  alignItems: "center",
                  padding: "0.55rem 0",
                  borderBottom: "1px solid #f1f5f9",
                }}
              >
                <div style={{ overflow: "hidden" }}>
                  <div
                    style={{
                      fontSize: "0.84rem",
                      fontWeight: 600,
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                    title={`${task.title} (${task.start_date} to ${task.deadline})`}
                  >
                    [{task.task_code}] {task.title}
                  </div>
                  <div style={{ fontSize: "0.74rem", color: "#64748b" }}>
                    {task.assignee} · {task.duration_days}d · Risk: {task.risk_level} (
                    {(task.effort_overrun_probability * 100).toFixed(0)}%)
                    {task.dependencies && task.dependencies.length > 0
                      ? ` · Deps: ${task.dependencies.join(", ")}`
                      : ""}
                  </div>
                </div>

                <div
                  style={{
                    position: "relative",
                    height: "24px",
                    background: "#f8fafc",
                    borderRadius: "6px",
                    border: "1px solid #e2e8f0",
                  }}
                >
                  <div
                    title={`${task.title}: ${task.start_date} → ${task.deadline} (${task.progress}% complete)`}
                    style={{
                      position: "absolute",
                      left: `${leftPct}%`,
                      width: `${Math.min(100 - leftPct, widthPct)}%`,
                      top: "3px",
                      bottom: "3px",
                      borderRadius: "4px",
                      background: `${barColor}33`,
                      border: `1px solid ${barColor}`,
                      overflow: "hidden",
                    }}
                  >
                    <div
                      style={{
                        width: `${task.progress}%`,
                        height: "100%",
                        background: barColor,
                      }}
                    />
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
