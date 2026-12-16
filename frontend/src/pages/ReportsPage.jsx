import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  Download,
  FileBarChart2,
  FileSpreadsheet,
  FileText,
  Info,
  Loader2,
  RefreshCw,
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
import { analyticsApi, projectsApi, ragApi } from "../api/client.js";
import { GanttChart } from "../components/GanttChart.jsx";
import { useToast } from "../context/ToastContext.jsx";

const RISK_COLORS = {
  Low: "#16a34a",
  Medium: "#2563eb",
  High: "#d97706",
  Critical: "#dc2626",
};

export function ReportsPage() {
  const { addToast } = useToast();
  const [projects, setProjects] = useState([]);
  const [selectedProject, setSelectedProject] = useState("");
  const [overview, setOverview] = useState(null);
  const [ragBench, setRagBench] = useState(null);
  const [loading, setLoading] = useState(true);
  const [exporting, setExporting] = useState("");
  const [error, setError] = useState("");

  const loadAnalytics = useCallback(async (projectId = "") => {
    setLoading(true);
    setError("");
    try {
      const [projList, overviewData, ragData] = await Promise.all([
        projectsApi.list(),
        analyticsApi.overview(projectId),
        ragApi.benchmark().catch(() => null),
      ]);
      setProjects(projList);
      setOverview(overviewData);
      setRagBench(ragData);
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
  const lim = overview?.model_limitations;

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <div>
          <h3 className="card-title" style={{ fontSize: "1.18rem", display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <FileBarChart2 size={20} color="#2563eb" />
            Project Analytics, Gantt Timeline &amp; Reports
          </h3>
          <span style={{ fontSize: "0.84rem", color: "#64748b" }}>
            Progress, assignee workload, overdue breakdown, ML risk distribution, and downloadable PDF/CSV reports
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
            <option value="">All Projects Portfolio</option>
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>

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

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleExportJson}
            disabled={!overview}
          >
            <Download size={14} />
            <span>JSON</span>
          </button>
        </div>
      </div>

      {lim && (
        <div className="alert alert-info" style={{ marginBottom: 0 }}>
          <Info size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
          <span>
            <strong>Scientific Transparency &amp; Limitations:</strong> {lim.disclaimer}{" "}
            ({lim.model_name}: Holdout Test ROC-AUC={lim.holdout_test_roc_auc}, PR-AUC=
            {lim.holdout_test_pr_auc}, FPR={lim.holdout_test_fpr}).
          </span>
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
              <div className="kpi-top">Projects / Active</div>
              <div className="kpi-value">
                {kpis.total_projects} / {kpis.active_projects}
              </div>
              <div className="kpi-sub">Total Planned Effort: {kpis.total_planned_hours}h</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top">Completion Rate</div>
              <div className="kpi-value">{kpis.completion_rate}%</div>
              <div className="kpi-sub">
                {kpis.completed_tasks}/{kpis.total_tasks} tasks completed
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top">Average Progress</div>
              <div className="kpi-value">{kpis.avg_progress}%</div>
              <div className="kpi-sub">{kpis.blocked_tasks} blocked tasks</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top">Calendar Overdue</div>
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
                Assignee Workload (Planned Hours &amp; Open Tasks)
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
              <h4 className="card-title" style={{ marginBottom: "0.75rem" }}>
                ML Effort-Overrun Risk Distribution
              </h4>
              {kpis.total_tasks === 0 ? (
                <p style={{ color: "#64748b", margin: 0 }}>Add tasks to compute risk distribution.</p>
              ) : (
                <div style={{ width: "100%", height: 250 }}>
                  <ResponsiveContainer>
                    <PieChart>
                      <Pie
                        data={overview.risk_distribution.filter((r) => r.count > 0)}
                        dataKey="count"
                        nameKey="label"
                        cx="50%"
                        cy="50%"
                        outerRadius={82}
                        label={({ label, count }) => `${label}: ${count}`}
                      >
                        {overview.risk_distribution
                          .filter((r) => r.count > 0)
                          .map((entry) => (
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
                Overdue vs. On-Track Tasks by Priority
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
              Project Timeline &amp; Gantt Visualization
            </h4>
            <GanttChart tasks={overview.gantt_timeline} />
          </div>

          {/* Neutral RAG Ablation Comparison */}
          {ragBench?.expanded && (
            <div className="card">
              <div className="card-header">
                <h4 className="card-title">
                  Phase 5 Expanded RAG Benchmark (30 Queries, 24 Pages — Empirical Results)
                </h4>
                <span style={{ fontSize: "0.78rem", color: "#64748b" }}>
                  BM25, Semantic, and Hybrid RRF are all retained; Semantic scored highest on this 30-query paraphrase-heavy suite
                </span>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Retrieval Mode</th>
                      <th>MRR</th>
                      <th>nDCG@5</th>
                      <th>Recall@1</th>
                      <th>Recall@3</th>
                      <th>Recall@5</th>
                      <th>Precision@1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(ragBench.expanded.modes).map(([mode, m]) => (
                      <tr key={mode}>
                        <td style={{ fontWeight: 600, textTransform: "uppercase" }}>{mode}</td>
                        <td>{m.mrr}</td>
                        <td>{m["ndcg@5"]}</td>
                        <td>{m["recall@1"]}</td>
                        <td>{m["recall@3"]}</td>
                        <td>{m["recall@5"]}</td>
                        <td>{m["precision@1"]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {(ragBench?.phase7?.gemini_qa || ragBench?.phase9_comparative?.table3_head_to_head) && (
            <div className="card">
              <div className="card-header">
                <h4 className="card-title">
                  Phase 7 &amp; Phase 9 Empirical RAG &amp; Baseline Benchmark Summary
                </h4>
                <span style={{ fontSize: "0.78rem", color: "#64748b" }}>
                  Saved experimental metrics from Phase 7 (live Gemini traps) &amp; Phase 9 (Alam et al. IEEE Access 2025)
                </span>
              </div>
              <div className="kpi-grid" style={{ marginBottom: 0 }}>
                {ragBench?.phase7?.gemini_qa && (
                  <div className="kpi-card">
                    <div className="kpi-top">Phase 7 Live Gemini Q&amp;A (n=28)</div>
                    <div className="kpi-value" style={{ fontSize: "1.15rem" }}>
                      {((ragBench.phase7.gemini_qa.answer_correctness_rate || 0) * 100).toFixed(1)}% Correct
                    </div>
                    <div className="kpi-sub">
                      Citation Prec:{" "}
                      {((ragBench.phase7.gemini_qa.citation_precision_retrieved || 0) * 100).toFixed(0)}% · Traps Refused:{" "}
                      {((ragBench.phase7.gemini_qa.unanswerable_handled_rate || 0) * 100).toFixed(0)}%
                    </div>
                  </div>
                )}
                {ragBench?.phase9_comparative?.table3_head_to_head && (
                  <div className="kpi-card">
                    <div className="kpi-top">Phase 9 Table 3 Head-to-Head (n=7)</div>
                    <div className="kpi-value" style={{ fontSize: "1.15rem" }}>
                      {((ragBench.phase9_comparative.table3_head_to_head.our_hybrid_rag_raw?.strict_fact_correct_rate || 0) * 100).toFixed(1)}% vs{" "}
                      {((ragBench.phase9_comparative.table3_head_to_head.alam_table3?.strict_fact_correct_rate || 0) * 100).toFixed(1)}%
                    </div>
                    <div className="kpi-sub">
                      Ours Latency:{" "}
                      {ragBench.phase9_comparative.table3_head_to_head.our_hybrid_rag_raw?.latency_sec_mean}s vs Baseline{" "}
                      {ragBench.phase9_comparative.table3_head_to_head.alam_table3?.reported_latency_sec_mean}s
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
