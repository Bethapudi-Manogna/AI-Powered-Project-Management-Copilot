const STATUS_MAP = {
  planning: { className: "badge-slate", label: "Planning" },
  active: { className: "badge-blue", label: "Active" },
  on_hold: { className: "badge-amber", label: "On Hold" },
  completed: { className: "badge-green", label: "Completed" },
  todo: { className: "badge-slate", label: "To Do" },
  in_progress: { className: "badge-blue", label: "In Progress" },
  blocked: { className: "badge-red", label: "Blocked" },
  low: { className: "badge-slate", label: "Low" },
  medium: { className: "badge-blue", label: "Medium" },
  high: { className: "badge-amber", label: "High" },
  critical: { className: "badge-red", label: "Critical" },
};

export function StatusBadge({ value }) {
  const cfg = STATUS_MAP[value] || { className: "badge-slate", label: value || "Unknown" };
  return <span className={`badge ${cfg.className}`}>{cfg.label}</span>;
}
