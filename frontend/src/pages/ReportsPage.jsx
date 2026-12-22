import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ChevronDown,
  Download,
  FileBarChart2,
  FileSpreadsheet,
  FileText,
  Info,
  Loader2,
  MoreHorizontal,
  RefreshCw,
  X,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { analyticsApi, projectsApi } from "../api/client.js";
import { GanttChart } from "../components/GanttChart.jsx";
import { useToast } from "../context/ToastContext.jsx";

const RISK_COLORS = {
  Low: "#16a34a",
  Medium: "#2563eb",
  High: "#d97706",
  Critical: "#dc2626",
};

const RISK_LEVELS = ["Low", "Medium", "High", "Critical"];

export function ReportsPage() {
  const { addToast } = useToast();
  const [projects, setProjects] = useState([]);
  const [selectedProject, setSelectedProject] = useState("");
  const [overview, setOverview] = useState(null);
  const [loading, setLoading] = useState(true);
  const [exporting, setExporting] = useState("");
  const [exportMenuOpen, setExportMenuOpen] = useState(false);
  const [showLimitationsInfo, setShowLimitationsInfo] = useState(false);
  const [riskPopulation, setRiskPopulation] = useState("open");
  const [error, setError] = useState("");
  const exportMenuRef = useRef(null);

  useEffect(() => {
    if (!exportMenuOpen) return undefined;
    const handleOutside = (event) => {
      if (exportMenuRef.current && !exportMenuRef.current.contains(event.target)) {
        setExportMenuOpen(false);
      }
    };
    const handleKey = (event) => {
      if (event.key === "Escape") setExportMenuOpen(false);
    };
    document.addEventListener("mousedown", handleOutside);
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      document.removeEventListener("keydown", handleKey);
    };
  }, [exportMenuOpen]);

  const loadAnalytics = useCallback(async (projectId = "") => {
    setLoading(true);
    setError("");
    try {
      const [projList, overviewData] = await Promise.all([
        projectsApi.list(),
        analyticsApi.overview(projectId),
      ]);
      setProjects(projList);
      setOverview(overviewData);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load analytics.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAnalytics(selectedProject);
  }, [loadAnalytics, selectedProject]);

  const handleDownloadCsv = async () => {
    setExporting("csv");
    try {
      await analyticsApi.downloadCsv(selectedProject);
      addToast("Downloaded CSV report.", "success");
    } catch (err) {
      addToast(err instanceof Error ? err.message : "CSV export failed.", "error");
    } finally {
      setExporting("");
    }
  };

  const handleDownloadPdf = async () => {
    setExporting("pdf");
    try {
      await analyticsApi.downloadPdf(selectedProject);
      addToast("Downloaded PDF executive report.", "success");
    } catch (err) {
      addToast(err instanceof Error ? err.message : "PDF export failed.", "error");
    } finally {
      setExporting("");
    }
  };

  const handleExportJson = () => {
    if (!overview) return;
    const blob = new Blob([JSON.stringify(overview, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `pm-copilot-analytics-${new Date().toISOString().slice(0, 10)}.json`;
    link.click();
    URL.revokeObjectURL(url);
    addToast("Exported analytics JSON.", "success");
  };

  if (loading && !overview) {
    return (
      <div className="loading-box">
        <Loader2 size={22} className="spin" />
        <span>Computing project analytics, Gantt timeline, and risk distribution...</span>
      </div>
    );
  }

  const kpis = overview?.kpis;
  const ganttList = overview?.gantt_timeline || [];
  const backendOpenDist = overview?.open_risk_distribution || [];
  const hasBackendOpenDist = backendOpenDist.length > 0;
  const hasFullTaskPopulation = Boolean(
    kpis && kpis.total_tasks > 0 && ganttList.length === kpis.total_tasks
  );
  const canComputeOpenScope = hasBackendOpenDist || hasFullTaskPopulation;
  const openTasksList = hasFullTaskPopulation
    ? ganttList.filter((t) => t.status !== "completed")
    : [];
  const openTaskCount = kpis
    ? kpis.open_tasks ??
      (hasBackendOpenDist
        ? backendOpenDist.reduce((sum, item) => sum + item.count, 0)
        : Math.max(0, kpis.total_tasks - kpis.completed_tasks))
    : 0;
  const activeRiskPopulation =
    canComputeOpenScope && riskPopulation === "open" ? "open" : "all";

  const riskChartData = (() => {
    if (!overview) return [];
    if (activeRiskPopulation === "open") {
      if (hasBackendOpenDist) {
        return backendOpenDist.filter((r) => r.count > 0);
      }
      const counts = { Low: 0, Medium: 0, High: 0, Critical: 0 };
      openTasksList.forEach((t) => {
        if (counts[t.risk_level] !== undefined) {
          counts[t.risk_level] += 1;
        }
      });
      return RISK_LEVELS.map((label) => ({ label, count: counts[label] })).filter(
        (r) => r.count > 0
      );
    }
    return (overview.risk_distribution || []).filter((r) => r.count > 0);
  })();

  const riskDistributionSubtitle = (() => {
    if (!kpis || kpis.total_tasks === 0) return "";
    if (activeRiskPopulation === "open") {
      return kpis.completed_tasks > 0
        ? `Open tasks (${openTaskCount}) · ${kpis.completed_tasks} completed excluded`
        : `Open tasks (${openTaskCount})`;
    }
    return `All tasks (${kpis.total_tasks})`;
  })();

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <div>
          <h3 className="card-title" style={{ fontSize: "1.18rem", display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <FileBarChart2 size={20} color="#2563eb" />
            Project Reports
          </h3>
          <span style={{ fontSize: "0.84rem", color: "#64748b" }}>
            Progress summaries, team workload, risk distribution, timeline, and report exports
          </span>
        </div>

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center" }}>
          <select
            className="select"
            aria-label="Filter analytics by project"
            style={{ width: "210px" }}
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
            className="btn btn-secondary btn-sm"
            aria-expanded={showLimitationsInfo}
            aria-label="Prediction limitations and methodology information"
            onClick={() => setShowLimitationsInfo((prev) => !prev)}
          >
            <Info size={14} />
            <span>About Estimates</span>
          </button>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => loadAnalytics(selectedProject)}
            disabled={loading}
          >
            <RefreshCw size={14} className={loading ? "spin" : ""} />
            <span>Refresh</span>
          </button>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleDownloadCsv}
            disabled={Boolean(exporting)}
          >
            <FileSpreadsheet size={14} />
            <span>{exporting === "csv" ? "Exporting..." : "Export CSV"}</span>
          </button>

          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={handleDownloadPdf}
            disabled={Boolean(exporting)}
          >
            <FileText size={14} />
            <span>{exporting === "pdf" ? "Generating PDF..." : "Export PDF"}</span>
          </button>

          <div className="menu-dropdown-wrap" ref={exportMenuRef}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              aria-haspopup="menu"
              aria-expanded={exportMenuOpen}
              onClick={() => setExportMenuOpen((prev) => !prev)}
              disabled={!overview}
            >
              <MoreHorizontal size={14} />
              <span>More Export Options</span>
              <ChevronDown size={13} />
            </button>
            {exportMenuOpen && (
              <div className="menu-dropdown" role="menu" aria-label="Additional export formats">
                <button
                  type="button"
                  role="menuitem"
                  className="menu-dropdown-item"
                  onClick={() => {
                    setExportMenuOpen(false);
                    handleExportJson();
                  }}
                >
                  <Download size={14} />
                  <span>Export JSON Data</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {showLimitationsInfo && (
        <div
          className="alert alert-info"
          role="region"
          aria-label="Prediction limitations and scope details"
          style={{ marginBottom: 0, justifyContent: "space-between", alignItems: "flex-start" }}
        >
          <div style={{ display: "flex", gap: "0.55rem", alignItems: "flex-start" }}>
            <Info size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
            <div style={{ fontSize: "0.86rem", lineHeight: 1.5 }}>
              <strong>How Risk Estimates Work:</strong> Task risk ratings estimate effort-overrun
              likelihood (whether work may exceed planned hours) separately from calendar deadlines.
              These scores are advisory planning aids based on historical project patterns and are
              not guaranteed delivery outcomes. Open-task counts exclude completed tasks so team
              attention stays on active work.
            </div>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            style={{ background: "transparent", padding: "0.2rem", color: "#1e40af" }}
            aria-label="Close estimate details"
            onClick={() => setShowLimitationsInfo(false)}
          >
            <X size={15} />
          </button>
        </div>
      )}

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {kpis && (
        <>
          <div className="kpi-grid" style={{ marginBottom: 0 }}>
            <div className="kpi-card">
              <div className="kpi-top">Active Projects</div>
              <div className="kpi-value">
                {kpis.active_projects} / {kpis.total_projects}
              </div>
              <div className="kpi-sub">Planned Effort: {kpis.total_planned_hours}h</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top">Task Completion</div>
              <div className="kpi-value">{kpis.completion_rate}%</div>
              <div className="kpi-sub">
                {kpis.completed_tasks} of {kpis.total_tasks} completed
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top">Average Progress</div>
              <div className="kpi-value">{kpis.avg_progress}%</div>
              <div className="kpi-sub">{kpis.blocked_tasks} blocked tasks</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top">Overdue Tasks</div>
              <div
                className="kpi-value"
                style={{ color: kpis.overdue_tasks > 0 ? "#b91c1c" : "#15803d" }}
              >
                {kpis.overdue_tasks}
              </div>
              <div className="kpi-sub">{kpis.due_soon_tasks} due within 3 days</div>
            </div>
          </div>

          {/* Charts Grid */}
          <div className="charts-grid" style={{ marginBottom: 0 }}>
            <div className="card">
              <h4 className="card-title" style={{ marginBottom: "0.75rem" }}>
                Team Workload
              </h4>
              {overview.workload_by_assignee.length === 0 ? (
                <p style={{ color: "#64748b", margin: 0 }}>No task workload data yet.</p>
              ) : (
                <div style={{ width: "100%", height: 250 }}>
                  <ResponsiveContainer>
                    <BarChart data={overview.workload_by_assignee}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="assignee" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="planned_hours" name="Planned Hours" fill="#2563eb" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="open_tasks" name="Open Tasks" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-header" style={{ marginBottom: "0.75rem" }}>
                <div>
                  <h4 className="card-title">Task Risk Distribution</h4>
                  {riskDistributionSubtitle && (
                    <span style={{ fontSize: "0.78rem", color: "#64748b" }}>
                      {riskDistributionSubtitle}
                    </span>
                  )}
                </div>
                {canComputeOpenScope && kpis.completed_tasks > 0 && (
                  <div style={{ display: "flex", gap: "0.3rem" }}>
                    <button
                      type="button"
                      className={`btn btn-sm ${activeRiskPopulation === "open" ? "btn-primary" : "btn-secondary"}`}
                      onClick={() => setRiskPopulation("open")}
                    >
                      Open ({openTaskCount})
                    </button>
                    <button
                      type="button"
                      className={`btn btn-sm ${activeRiskPopulation === "all" ? "btn-primary" : "btn-secondary"}`}
                      onClick={() => setRiskPopulation("all")}
                    >
                      All ({kpis.total_tasks})
                    </button>
                  </div>
                )}
              </div>
              {riskChartData.length === 0 ? (
                <p style={{ color: "#64748b", margin: 0 }}>No tasks in the selected risk scope.</p>
              ) : (
                <div style={{ width: "100%", height: 250 }}>
                  <ResponsiveContainer>
                    <PieChart>
                      <Pie
                        data={riskChartData}
                        dataKey="count"
                        nameKey="label"
                        cx="50%"
                        cy="50%"
                        outerRadius={82}
                        label={({ label, count }) => `${label}: ${count}`}
                      >
                        {riskChartData.map((entry) => (
                          <Cell key={entry.label} fill={RISK_COLORS[entry.label] || "#64748b"} />
                        ))}
                      </Pie>
                      <Tooltip />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="card">
              <h4 className="card-title" style={{ marginBottom: "0.75rem" }}>
                Schedule Health by Priority
              </h4>
              {kpis.total_tasks === 0 ? (
                <p style={{ color: "#64748b", margin: 0 }}>No task schedule data yet.</p>
              ) : (
                <div style={{ width: "100%", height: 250 }}>
                  <ResponsiveContainer>
                    <BarChart data={overview.overdue_by_priority}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="priority" tick={{ fontSize: 11 }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="on_track_count" name="On Track" stackId="a" fill="#16a34a" />
                      <Bar dataKey="overdue_count" name="Overdue" stackId="a" fill="#dc2626" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>

          {/* Gantt Timeline */}
          <div className="card">
            <h4 className="card-title" style={{ marginBottom: "0.75rem" }}>
              Project Timeline
            </h4>
            <GanttChart tasks={overview.gantt_timeline} />
          </div>
        </>
      )}
    </div>
  );
}
