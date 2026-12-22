import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  CalendarClock,
  CheckCircle2,
  FolderKanban,
  Loader2,
  RefreshCw,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { dashboardApi, projectsApi } from "../api/client.js";
import { StatusBadge } from "../components/StatusBadge.jsx";

const STATUS_COLORS = {
  todo: "#94a3b8",
  in_progress: "#2563eb",
  blocked: "#dc2626",
  completed: "#16a34a",
};

const PRIORITY_COLORS = {
  low: "#94a3b8",
  medium: "#3b82f6",
  high: "#d97706",
  critical: "#dc2626",
};

export function DashboardPage() {
  const [projects, setProjects] = useState([]);
  const [selectedProject, setSelectedProject] = useState("");
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadData = useCallback(async (projectId = "") => {
    setLoading(true);
    setError("");
    try {
      const [projList, summaryData] = await Promise.all([
        projectsApi.list(),
        dashboardApi.summary(projectId),
      ]);
      setProjects(projList);
      setSummary(summaryData);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard data.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData(selectedProject);
  }, [loadData, selectedProject]);

  if (loading && !summary) {
    return (
      <div className="loading-box">
        <Loader2 size={22} className="spin" />
        <span>Loading dashboard analytics...</span>
      </div>
    );
  }

  const kpis = summary?.kpis;

  return (
    <div>
      <div className="card-header" style={{ marginBottom: "1rem" }}>
        <div>
          <h3 className="card-title" style={{ fontSize: "1.18rem" }}>
            Project Overview & Progress
          </h3>
          <span style={{ fontSize: "0.84rem", color: "#64748b" }}>
            Live project progress, task completion, workload, and upcoming deadlines
          </span>
        </div>

        <div style={{ display: "flex", gap: "0.6rem", alignItems: "center", flexWrap: "wrap" }}>
          <select
            className="select"
            aria-label="Filter dashboard by project"
            style={{ width: "220px" }}
            value={selectedProject}
            onChange={(e) => setSelectedProject(e.target.value)}
          >
            <option value="">All Projects</option>
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => loadData(selectedProject)}
            disabled={loading}
          >
            <RefreshCw size={15} className={loading ? "spin" : ""} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {kpis && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-top">
                <span>Projects</span>
                <FolderKanban size={17} color="#2563eb" />
              </div>
              <div className="kpi-value">{kpis.total_projects}</div>
              <div className="kpi-sub">{kpis.active_projects} active</div>
            </div>

            <div className="kpi-card">
              <div className="kpi-top">
                <span>Total Tasks</span>
                <CheckCircle2 size={17} color="#16a34a" />
              </div>
              <div className="kpi-value">{kpis.total_tasks}</div>
              <div className="kpi-sub">
                {kpis.open_tasks ?? Math.max(0, kpis.total_tasks - kpis.completed_tasks)} open ·{" "}
                {kpis.completed_tasks} completed ({kpis.completion_rate}%)
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-top">
                <span>Average Progress</span>
                <TrendingUp size={17} color="#0284c7" />
              </div>
              <div className="kpi-value">{kpis.avg_progress}%</div>
              <div className="kpi-sub">
                {kpis.in_progress_tasks} in progress · {kpis.blocked_tasks} blocked ·{" "}
                {kpis.total_planned_hours ?? 0}h planned
              </div>
            </div>

            <div
              className="kpi-card"
              style={
                kpis.overdue_tasks > 0
                  ? { borderColor: "#fecaca", background: "#fff5f5" }
                  : undefined
              }
            >
              <div className="kpi-top">
                <span>Overdue Tasks</span>
                <AlertTriangle
                  size={17}
                  color={kpis.overdue_tasks > 0 ? "#dc2626" : "#64748b"}
                />
              </div>
              <div
                className="kpi-value"
                style={{ color: kpis.overdue_tasks > 0 ? "#b91c1c" : "#0f172a" }}
              >
                {kpis.overdue_tasks}
              </div>
              <div className="kpi-sub">{kpis.due_soon_tasks} due within 3 days</div>
            </div>
          </div>

          {kpis.total_projects === 0 ? (
            <div className="card" style={{ textAlign: "center", padding: "2.5rem 1.5rem" }}>
              <FolderKanban size={34} color="#64748b" style={{ marginBottom: "0.6rem" }} />
              <h3 style={{ margin: "0 0 0.4rem" }}>No projects yet</h3>
              <p style={{ margin: "0 0 1rem", color: "#64748b" }}>
                Create your first project and add tasks manually or via CSV upload to populate analytics.
              </p>
              <Link to="/projects" className="btn btn-primary">
                Go to Projects
              </Link>
            </div>
          ) : (
            <>
              <div className="charts-grid">
                <div className="card">
                  <div className="card-header">
                    <h4 className="card-title">Project Average Progress (%)</h4>
                  </div>
                  <div style={{ width: "100%", height: 260 }}>
                    <ResponsiveContainer>
                      <BarChart data={summary.project_progress}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                        <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                        <Tooltip />
                        <Bar dataKey="avg_progress" name="Avg Progress %" fill="#2563eb" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="card">
                  <div className="card-header">
                    <h4 className="card-title">Task Status Distribution</h4>
                  </div>
                  <div style={{ width: "100%", height: 260 }}>
                    <ResponsiveContainer>
                      <PieChart>
                        <Pie
                          data={summary.status_breakdown.filter((s) => s.count > 0)}
                          dataKey="count"
                          nameKey="label"
                          cx="50%"
                          cy="50%"
                          outerRadius={85}
                          label={({ label, count }) => `${label.replace("_", " ")}: ${count}`}
                        >
                          {summary.status_breakdown
                            .filter((s) => s.count > 0)
                            .map((entry) => (
                              <Cell
                                key={entry.label}
                                fill={STATUS_COLORS[entry.label] || "#64748b"}
                              />
                            ))}
                        </Pie>
                        <Tooltip />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="card">
                  <div className="card-header">
                    <h4 className="card-title">Task Priority Breakdown</h4>
                  </div>
                  <div style={{ width: "100%", height: 260 }}>
                    <ResponsiveContainer>
                      <BarChart data={summary.priority_breakdown}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="label" tick={{ fontSize: 12 }} />
                        <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                        <Tooltip />
                        <Bar dataKey="count" name="Tasks" radius={[6, 6, 0, 0]}>
                          {summary.priority_breakdown.map((entry) => (
                            <Cell
                              key={entry.label}
                              fill={PRIORITY_COLORS[entry.label] || "#2563eb"}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <div className="two-col">
                <div className="card">
                  <div className="card-header">
                    <h4 className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                      <AlertTriangle size={17} color="#dc2626" />
                      Overdue Task Indicators
                    </h4>
                    <Link to="/tasks?overdue=true" className="btn btn-secondary btn-sm">
                      View All
                    </Link>
                  </div>

                  {summary.overdue_task_list.length === 0 ? (
                    <p style={{ color: "#15803d", fontSize: "0.9rem", margin: 0 }}>
                      All active tasks are currently on schedule.
                    </p>
                  ) : (
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Task</th>
                            <th>Priority</th>
                            <th>Overdue</th>
                            <th>Progress</th>
                          </tr>
                        </thead>
                        <tbody>
                          {summary.overdue_task_list.map((item) => (
                            <tr key={item.id}>
                              <td>
                                <div style={{ fontWeight: 600 }}>{item.title}</div>
                                <div style={{ fontSize: "0.78rem", color: "#64748b" }}>
                                  {item.project_name} · {item.assignee}
                                </div>
                              </td>
                              <td>
                                <StatusBadge value={item.priority} />
                              </td>
                              <td>
                                <span className="badge badge-red">{item.days_overdue}d late</span>
                              </td>
                              <td>{item.progress}%</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                <div className="card">
                  <div className="card-header">
                    <h4 className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                      <CalendarClock size={17} color="#2563eb" />
                      Upcoming Deadlines (Next 14 Days)
                    </h4>
                    <Link to="/tasks" className="btn btn-secondary btn-sm">
                      Manage Tasks
                    </Link>
                  </div>

                  {summary.upcoming_deadlines.length === 0 ? (
                    <p style={{ color: "#64748b", fontSize: "0.9rem", margin: 0 }}>
                      No pending tasks due within the next 14 days.
                    </p>
                  ) : (
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Task</th>
                            <th>Assignee</th>
                            <th>Due</th>
                            <th>Progress</th>
                          </tr>
                        </thead>
                        <tbody>
                          {summary.upcoming_deadlines.map((item) => (
                            <tr key={item.id}>
                              <td>
                                <div style={{ fontWeight: 600 }}>{item.title}</div>
                                <div style={{ fontSize: "0.78rem", color: "#64748b" }}>
                                  {item.project_name}
                                </div>
                              </td>
                              <td>{item.assignee}</td>
                              <td>
                                <span
                                  className={`badge ${
                                    item.days_remaining <= 3 ? "badge-amber" : "badge-blue"
                                  }`}
                                >
                                  {item.days_remaining === 0
                                    ? "Today"
                                    : `In ${item.days_remaining}d`}
                                </span>
                              </td>
                              <td>{item.progress}%</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
}
