import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  FlaskConical,
  Info,
  Lightbulb,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sliders,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { mlApi, projectsApi } from "../api/client.js";
import { StatusBadge } from "../components/StatusBadge.jsx";
import { cleanRecommendationRationale, sanitizeUserFacingText } from "../utils/textSanitizer.js";

const RISK_BADGE_MAP = {
  Low: "badge-green",
  Medium: "badge-blue",
  High: "badge-amber",
  Critical: "badge-red",
};

function RiskBadge({ level }) {
  return <span className={`badge ${RISK_BADGE_MAP[level] || "badge-slate"}`}>{level}</span>;
}

function ShapChart({ contributions }) {
  const topContribs = [...(contributions || [])].slice(0, 8).reverse();
  if (topContribs.length === 0) return null;

  return (
    <div style={{ width: "100%", height: 260 }}>
      <ResponsiveContainer>
        <BarChart data={topContribs} layout="vertical" margin={{ left: 20, right: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis type="number" tick={{ fontSize: 11 }} />
          <YAxis type="category" dataKey="label" width={155} tick={{ fontSize: 11 }} />
          <Tooltip
            formatter={(value, _name, item) => [
              `${Number(value) >= 0 ? "+" : ""}${Number(value).toFixed(4)} (value: ${item?.payload?.value})`,
              "Risk Impact",
            ]}
          />
          <ReferenceLine x={0} stroke="#0f172a" />
          <Bar dataKey="shap_value" name="Risk Factor Impact" radius={[4, 4, 4, 4]}>
            {topContribs.map((entry) => (
              <Cell
                key={entry.feature}
                fill={entry.shap_value >= 0 ? "#dc2626" : "#16a34a"}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function RecommendationsList({ items }) {
  if (!items || items.length === 0) return null;
  return (
    <div style={{ display: "grid", gap: "0.65rem" }}>
      {items.map((rec, idx) => (
        <div
          key={`${rec.title}-${idx}`}
          style={{
            border: "1px solid #e2e8f0",
            borderRadius: "8px",
            padding: "0.75rem 0.9rem",
            background: "#f8fafc",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.5rem" }}>
            <strong style={{ fontSize: "0.9rem" }}>{sanitizeUserFacingText(rec.title)}</strong>
            <span
              className={`badge ${
                rec.severity === "critical"
                  ? "badge-red"
                  : rec.severity === "high"
                  ? "badge-amber"
                  : rec.severity === "medium"
                  ? "badge-blue"
                  : "badge-green"
              }`}
            >
              {sanitizeUserFacingText(rec.category)}
            </span>
          </div>
          <p style={{ margin: "0.35rem 0 0.25rem", fontSize: "0.86rem", color: "#1e293b" }}>
            {cleanRecommendationRationale(rec.action)}
          </p>
          <div style={{ fontSize: "0.78rem", color: "#64748b" }}>
            {cleanRecommendationRationale(rec.rationale)}
          </div>
        </div>
      ))}
    </div>
  );
}

export function RiskAnalysisPage() {
  const [searchParams] = useSearchParams();
  const showResearchTab = searchParams.get("research") === "1";
  const [activeTab, setActiveTab] = useState("assessment");
  const [projects, setProjects] = useState([]);
  const [selectedProjectId, setSelectedProjectId] = useState("");
  const [assessment, setAssessment] = useState(null);
  const [selectedTask, setSelectedTask] = useState(null);
  const [taskScopeFilter, setTaskScopeFilter] = useState("open");
  const [benchmark, setBenchmark] = useState(null);

  const [loadingProjects, setLoadingProjects] = useState(true);
  const [loadingRisk, setLoadingRisk] = useState(false);
  const [error, setError] = useState("");

  // What-If Simulator state
  const [whatIfForm, setWhatIfForm] = useState({
    title: "Refactor distributed task scheduler",
    description: "Decompose queue workers and update retry checkpoints.",
    planned_hours: 24,
    priority: "high",
    dependency_count: 2,
    has_assignee: true,
    start_date: "",
  });
  const [whatIfResult, setWhatIfResult] = useState(null);
  const [runningWhatIf, setRunningWhatIf] = useState(false);

  const loadInitial = useCallback(async () => {
    setLoadingProjects(true);
    setError("");
    try {
      const [projList, benchData] = await Promise.all([
        projectsApi.list(),
        mlApi.benchmark(),
      ]);
      setProjects(projList);
      setBenchmark(benchData);
      if (projList.length > 0) {
        setSelectedProjectId((prev) => prev || projList[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to initialize Risk Analysis.");
    } finally {
      setLoadingProjects(false);
    }
  }, []);

  useEffect(() => {
    loadInitial();
  }, [loadInitial]);

  const loadProjectRisk = useCallback(async (projectId) => {
    if (!projectId) {
      setAssessment(null);
      setSelectedTask(null);
      return;
    }
    setLoadingRisk(true);
    setError("");
    try {
      const data = await mlApi.projectRisk(projectId);
      setAssessment(data);
      const firstOpen = (data.tasks || []).find((t) => t.status !== "completed");
      setSelectedTask(firstOpen || data.tasks[0] || null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to evaluate project risk.");
    } finally {
      setLoadingRisk(false);
    }
  }, []);

  useEffect(() => {
    if (selectedProjectId) {
      loadProjectRisk(selectedProjectId);
    }
  }, [selectedProjectId, loadProjectRisk]);

  const runWhatIf = async (e) => {
    e.preventDefault();
    setRunningWhatIf(true);
    setError("");
    try {
      const result = await mlApi.predictWhatIf({
        ...whatIfForm,
        planned_hours: Number(whatIfForm.planned_hours || 0),
        dependency_count: Number(whatIfForm.dependency_count || 0),
        start_date: whatIfForm.start_date || null,
      });
      setWhatIfResult(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "What-if simulation failed.");
    } finally {
      setRunningWhatIf(false);
    }
  };

  if (loadingProjects) {
    return (
      <div className="loading-box">
        <Loader2 size={22} className="spin" />
        <span>Loading Risk Analysis...</span>
      </div>
    );
  }

  return (
    <div>
      <div className="card-header" style={{ marginBottom: "0.9rem" }}>
        <div>
          <h3 className="card-title" style={{ fontSize: "1.18rem", display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <ShieldAlert size={20} color="#2563eb" />
            Risk Analysis
          </h3>
          <span style={{ fontSize: "0.84rem", color: "#64748b" }}>
            Estimate task effort-overrun risk, explore key risk factors, and simulate schedule scenarios
          </span>
        </div>

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button
            type="button"
            className={`btn ${activeTab === "assessment" ? "btn-primary" : "btn-secondary"} btn-sm`}
            onClick={() => setActiveTab("assessment")}
          >
            <AlertTriangle size={15} />
            <span>Project Risk</span>
          </button>
          <button
            type="button"
            className={`btn ${activeTab === "whatif" ? "btn-primary" : "btn-secondary"} btn-sm`}
            onClick={() => setActiveTab("whatif")}
          >
            <Sliders size={15} />
            <span>What-If Simulator</span>
          </button>
          {showResearchTab && (
            <button
              type="button"
              className={`btn ${activeTab === "benchmark" ? "btn-primary" : "btn-secondary"} btn-sm`}
              onClick={() => setActiveTab("benchmark")}
            >
              <FlaskConical size={15} />
              <span>Research Benchmark</span>
            </button>
          )}
        </div>
      </div>

      <div className="alert alert-info" style={{ marginBottom: "1rem" }}>
        <Info size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
        <span>
          <strong>Advisory:</strong> Risk scores estimate the likelihood of effort exceeding planned
          hours across open tasks and are advisory only—not guaranteed completion dates.
        </span>
      </div>

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {activeTab === "assessment" && (
        <>
          <div className="card" style={{ marginBottom: "1rem" }}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
                <label htmlFor="risk-project-select" style={{ fontWeight: 600, fontSize: "0.9rem" }}>
                  Select Project:
                </label>
                <select
                  id="risk-project-select"
                  className="select"
                  style={{ width: "260px" }}
                  value={selectedProjectId}
                  onChange={(e) => setSelectedProjectId(e.target.value)}
                  disabled={projects.length === 0}
                >
                  {projects.length === 0 && <option value="">No projects available</option>}
                  {projects.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </div>

              {selectedProjectId && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => loadProjectRisk(selectedProjectId)}
                  disabled={loadingRisk}
                >
                  <RefreshCw size={14} className={loadingRisk ? "spin" : ""} />
                  <span>Re-evaluate</span>
                </button>
              )}
            </div>
          </div>

          {projects.length === 0 ? (
            <div className="card" style={{ textAlign: "center", padding: "2.25rem" }}>
              <p style={{ margin: "0 0 1rem", color: "#64748b" }}>
                Create a project and add tasks to evaluate effort-overrun risk and recommendations.
              </p>
              <Link to="/projects" className="btn btn-primary">
                Go to Projects
              </Link>
            </div>
          ) : loadingRisk ? (
            <div className="loading-box">
              <Loader2 size={22} className="spin" />
              <span>Analyzing project risk factors...</span>
            </div>
          ) : assessment ? (
            <>
              <div className="kpi-grid">
                <div className="kpi-card">
                  <div className="kpi-top">Overall Risk Level</div>
                  <div className="kpi-value" style={{ fontSize: "1.4rem" }}>
                    <RiskBadge level={assessment.project_risk_level} />
                  </div>
                  <div className="kpi-sub">
                    Risk Index: {(assessment.project_risk_score * 100).toFixed(1)}%
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-top">Open Tasks Reviewed</div>
                  <div className="kpi-value">{assessment.open_tasks}</div>
                  <div className="kpi-sub">{assessment.total_tasks} total tasks in project</div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-top">High &amp; Critical Risk</div>
                  <div className="kpi-value">
                    {assessment.high_risk_tasks + assessment.critical_risk_tasks}
                  </div>
                  <div className="kpi-sub">
                    {assessment.critical_risk_tasks} Critical · {assessment.high_risk_tasks} High (open tasks)
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-top">Overdue Open Tasks</div>
                  <div
                    className="kpi-value"
                    style={{ color: assessment.overdue_tasks > 0 ? "#b91c1c" : "#15803d" }}
                  >
                    {assessment.overdue_tasks}
                  </div>
                  <div className="kpi-sub">
                    Avg. Effort-Overrun Risk: {(assessment.mean_open_overrun_probability * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              <div className="card" style={{ marginBottom: "1rem" }}>
                <div className="card-header">
                  <h4 className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                    <Lightbulb size={17} color="#d97706" />
                    Recommended Project Actions
                  </h4>
                </div>
                <RecommendationsList items={assessment.project_recommendations} />
              </div>

              {assessment.tasks.length === 0 ? (
                <div className="card" style={{ textAlign: "center", padding: "2rem" }}>
                  <p style={{ margin: "0 0 0.9rem", color: "#64748b" }}>
                    This project has no tasks yet. Add tasks or upload a CSV first.
                  </p>
                  <Link to={`/tasks?project_id=${assessment.project_id}`} className="btn btn-primary">
                    Add Tasks
                  </Link>
                </div>
              ) : (() => {
                const openTasksOnly = assessment.tasks.filter((t) => t.status !== "completed");
                const displayedTasks = taskScopeFilter === "open" ? openTasksOnly : assessment.tasks;
                const completedCount = assessment.tasks.length - openTasksOnly.length;

                return (
                <div className="two-col">
                  <div className="card">
                    <div className="card-header">
                      <div>
                        <h4 className="card-title">Task Effort-Overrun Rankings</h4>
                        <span style={{ fontSize: "0.78rem", color: "#64748b" }}>
                          {taskScopeFilter === "open"
                            ? `Showing ${openTasksOnly.length} open task(s)${completedCount > 0 ? ` · ${completedCount} completed excluded` : ""}`
                            : `Showing all ${assessment.tasks.length} tasks (includes ${completedCount} completed)`}
                        </span>
                      </div>
                      {completedCount > 0 && (
                        <div style={{ display: "flex", gap: "0.35rem" }}>
                          <button
                            type="button"
                            className={`btn btn-sm ${taskScopeFilter === "open" ? "btn-primary" : "btn-secondary"}`}
                            onClick={() => setTaskScopeFilter("open")}
                          >
                            Open ({openTasksOnly.length})
                          </button>
                          <button
                            type="button"
                            className={`btn btn-sm ${taskScopeFilter === "all" ? "btn-primary" : "btn-secondary"}`}
                            onClick={() => setTaskScopeFilter("all")}
                          >
                            All ({assessment.tasks.length})
                          </button>
                        </div>
                      )}
                    </div>
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Task</th>
                            <th>Overrun Risk</th>
                            <th>Level</th>
                            <th>Status</th>
                          </tr>
                        </thead>
                        <tbody>
                          {displayedTasks.map((t) => {
                            const isSelected = selectedTask?.task_id === t.task_id;
                            return (
                              <tr
                                key={t.task_id}
                                onClick={() => setSelectedTask(t)}
                                style={{
                                  cursor: "pointer",
                                  background: isSelected ? "#eff6ff" : undefined,
                                }}
                              >
                                <td>
                                  <div style={{ fontWeight: 600 }}>{t.title}</div>
                                  <div style={{ fontSize: "0.76rem", color: "#64748b" }}>
                                    {t.task_code} · {t.planned_hours}h · {t.dependency_count} dep(s)
                                  </div>
                                </td>
                                <td style={{ fontWeight: 600 }}>
                                  {(t.effort_overrun_probability * 100).toFixed(1)}%
                                </td>
                                <td>
                                  <RiskBadge level={t.risk_level} />
                                </td>
                                <td>
                                  {t.is_overdue ? (
                                    <span className="badge badge-red">Overdue</span>
                                  ) : (
                                    <StatusBadge value={t.status} />
                                  )}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {selectedTask && (
                    <div className="card">
                      <div className="card-header">
                        <div>
                          <h4 className="card-title">{selectedTask.title}</h4>
                          <span style={{ fontSize: "0.8rem", color: "#64748b" }}>
                            {selectedTask.task_code} · {selectedTask.planned_hours}h planned
                          </span>
                        </div>
                        <div style={{ textAlign: "right" }}>
                          <RiskBadge level={selectedTask.risk_level} />
                          <div style={{ fontSize: "0.82rem", fontWeight: 600, marginTop: "0.2rem" }}>
                            {(selectedTask.effort_overrun_probability * 100).toFixed(1)}% Overrun Risk
                          </div>
                        </div>
                      </div>

                      <h5 style={{ margin: "0 0 0.25rem", fontSize: "0.88rem" }}>
                        Key Risk Factors
                      </h5>
                      <div style={{ fontSize: "0.76rem", color: "#64748b", marginBottom: "0.45rem" }}>
                        Red increases effort-overrun risk; green reduces risk.
                      </div>
                      <ShapChart contributions={selectedTask.shap_contributions} />

                      <h5 style={{ margin: "0.9rem 0 0.5rem", fontSize: "0.88rem" }}>
                        Suggested Next Steps
                      </h5>
                      <RecommendationsList items={selectedTask.recommendations} />
                    </div>
                  )}
                </div>
                );
              })()}
            </>
          ) : null}
        </>
      )}

      {activeTab === "whatif" && (
        <div className="two-col">
          <div className="card">
            <h4 className="card-title" style={{ marginBottom: "0.9rem" }}>
              What-If Task Risk Simulator
            </h4>
            <form onSubmit={runWhatIf}>
              <div className="field">
                <label htmlFor="wi-title">Task Title</label>
                <input
                  id="wi-title"
                  className="input"
                  required
                  minLength={2}
                  value={whatIfForm.title}
                  onChange={(e) => setWhatIfForm({ ...whatIfForm, title: e.target.value })}
                />
              </div>
              <div className="field">
                <label htmlFor="wi-desc">Task Description</label>
                <textarea
                  id="wi-desc"
                  className="textarea"
                  rows={3}
                  value={whatIfForm.description}
                  onChange={(e) => setWhatIfForm({ ...whatIfForm, description: e.target.value })}
                />
              </div>
              <div className="form-grid">
                <div className="field">
                  <label htmlFor="wi-hours">Planned Hours</label>
                  <input
                    id="wi-hours"
                    className="input"
                    type="number"
                    min={0}
                    step="0.5"
                    value={whatIfForm.planned_hours}
                    onChange={(e) =>
                      setWhatIfForm({ ...whatIfForm, planned_hours: e.target.value })
                    }
                  />
                </div>
                <div className="field">
                  <label htmlFor="wi-prio">Priority</label>
                  <select
                    id="wi-prio"
                    className="select"
                    value={whatIfForm.priority}
                    onChange={(e) => setWhatIfForm({ ...whatIfForm, priority: e.target.value })}
                  >
                    <option value="low">Low</option>
                    <option value="medium">Medium</option>
                    <option value="high">High</option>
                    <option value="critical">Critical</option>
                  </select>
                </div>
                <div className="field">
                  <label htmlFor="wi-deps">Dependency Count</label>
                  <input
                    id="wi-deps"
                    className="input"
                    type="number"
                    min={0}
                    value={whatIfForm.dependency_count}
                    onChange={(e) =>
                      setWhatIfForm({ ...whatIfForm, dependency_count: e.target.value })
                    }
                  />
                </div>
                <div className="field">
                  <label htmlFor="wi-start">Planned Start Date (optional)</label>
                  <input
                    id="wi-start"
                    className="input"
                    type="date"
                    value={whatIfForm.start_date}
                    onChange={(e) => setWhatIfForm({ ...whatIfForm, start_date: e.target.value })}
                  />
                </div>
              </div>
              <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "1rem" }}>
                <input
                  type="checkbox"
                  checked={whatIfForm.has_assignee}
                  onChange={(e) => setWhatIfForm({ ...whatIfForm, has_assignee: e.target.checked })}
                />
                Task has a dedicated assignee
              </label>
              <button type="submit" className="btn btn-primary" disabled={runningWhatIf}>
                {runningWhatIf && <Loader2 size={15} className="spin" />}
                <span>Estimate Risk</span>
              </button>
            </form>
          </div>

          <div className="card">
            <h4 className="card-title" style={{ marginBottom: "0.9rem" }}>
              Estimated Risk &amp; Key Factors
            </h4>
            {!whatIfResult ? (
              <p style={{ color: "#64748b", margin: 0 }}>
                Adjust the hypothetical task attributes and click &ldquo;Estimate Risk&rdquo;
                to inspect effort-overrun likelihood and key contributing factors.
              </p>
            ) : (
              <>
                <div style={{ display: "flex", alignItems: "center", gap: "0.8rem", marginBottom: "1rem" }}>
                  <div style={{ fontSize: "1.6rem", fontWeight: 700 }}>
                    {(whatIfResult.effort_overrun_probability * 100).toFixed(1)}%
                  </div>
                  <RiskBadge level={whatIfResult.risk_level} />
                </div>
                <ShapChart contributions={whatIfResult.shap_contributions} />
                <h5 style={{ margin: "0.9rem 0 0.5rem", fontSize: "0.88rem" }}>
                  Suggested Next Steps
                </h5>
                <RecommendationsList items={whatIfResult.recommendations} />
              </>
            )}
          </div>
        </div>
      )}

      {showResearchTab && activeTab === "benchmark" && benchmark && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="card">
            <div className="card-header">
              <h4 className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                <BarChart3 size={18} color="#2563eb" />
                JOSSE Jira Dataset & Chronological Model Comparison
              </h4>
              <span className="badge badge-green">
                <CheckCircle2 size={13} />
                Winner: {benchmark.selected_model}
              </span>
            </div>

            <div className="kpi-grid" style={{ marginBottom: "1rem" }}>
              <div className="kpi-card">
                <div className="kpi-top">Clean Labeled Issues</div>
                <div className="kpi-value">{benchmark.dataset_summary?.final_clean_rows}</div>
                <div className="kpi-sub">Spring, JBoss & Apache ASF Jira</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-top">Effort Overrun Rate</div>
                <div className="kpi-value">
                  {((benchmark.dataset_summary?.overrun_rate || 0) * 100).toFixed(2)}%
                </div>
                <div className="kpi-sub">Time Spent &gt; Original Estimate</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-top">Selection Criterion</div>
                <div className="kpi-value" style={{ fontSize: "1rem" }}>
                  Validation ROC-AUC &amp; Brier
                </div>
                <div className="kpi-sub">Chronological 70 / 15 / 15 split</div>
              </div>
            </div>

            {benchmark.before_vs_after_test?.before && benchmark.before_vs_after_test?.after && (
              <div className="alert alert-info" style={{ marginBottom: "1rem" }}>
                <Info size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
                <span>
                  <strong>Before vs. After Holdout Test:</strong>{" "}
                  {benchmark.before_vs_after_test.before_model} (ROC-AUC{" "}
                  {benchmark.before_vs_after_test.before.roc_auc}, PR-AUC{" "}
                  {benchmark.before_vs_after_test.before.pr_auc}, Acc{" "}
                  {benchmark.before_vs_after_test.before.accuracy}, FPR{" "}
                  {benchmark.before_vs_after_test.before.false_positive_rate}) →{" "}
                  <strong>{benchmark.before_vs_after_test.after_model}</strong> (ROC-AUC{" "}
                  <strong>{benchmark.before_vs_after_test.after.roc_auc}</strong>, PR-AUC{" "}
                  <strong>{benchmark.before_vs_after_test.after.pr_auc}</strong>, Acc{" "}
                  <strong>{benchmark.before_vs_after_test.after.accuracy}</strong>, FPR{" "}
                  <strong>{benchmark.before_vs_after_test.after.false_positive_rate}</strong>, Brier{" "}
                  <strong>{benchmark.before_vs_after_test.after.brier_score}</strong>).
                </span>
              </div>
            )}

            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Model / Baseline</th>
                    <th>Split</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>Specificity</th>
                    <th>F1</th>
                    <th>ROC-AUC</th>
                    <th>PR-AUC</th>
                    <th>Brier</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(benchmark.baselines || {}).map(([name, m]) => {
                    const metrics = m.test;
                    return (
                      <tr key={`${name}-test`} style={{ color: "#475569" }}>
                        <td>{name} (Baseline)</td>
                        <td>Test</td>
                        <td>{metrics.accuracy}</td>
                        <td>{metrics.precision}</td>
                        <td>{metrics.recall}</td>
                        <td>{metrics.specificity ?? "—"}</td>
                        <td>{metrics.f1_score}</td>
                        <td>{metrics.roc_auc}</td>
                        <td>{metrics.pr_auc}</td>
                        <td>{metrics.brier_score ?? "—"}</td>
                      </tr>
                    );
                  })}
                  {Object.entries(benchmark.models || {}).flatMap(([name, m]) =>
                    ["validation", "test"].map((split) => {
                      const metrics = m[split];
                      return (
                        <tr
                          key={`${name}-${split}`}
                          style={
                            name === benchmark.selected_model && split === "test"
                              ? { background: "#eff6ff", fontWeight: 600 }
                              : undefined
                          }
                        >
                          <td>
                            {name}
                            {name === benchmark.selected_model && split === "validation" && (
                              <span className="badge badge-blue" style={{ marginLeft: "0.4rem" }}>
                                Selected
                              </span>
                            )}
                          </td>
                          <td style={{ textTransform: "capitalize" }}>{split}</td>
                          <td>{metrics.accuracy}</td>
                          <td>{metrics.precision}</td>
                          <td>{metrics.recall}</td>
                          <td>{metrics.specificity ?? "—"}</td>
                          <td>{metrics.f1_score}</td>
                          <td>{metrics.roc_auc}</td>
                          <td>{metrics.pr_auc}</td>
                          <td>{metrics.brier_score ?? "—"}</td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <h4 className="card-title" style={{ marginBottom: "0.8rem" }}>
              Global SHAP Feature Importance ({benchmark.selected_model})
            </h4>
            <div style={{ width: "100%", height: 320 }}>
              <ResponsiveContainer>
                <BarChart
                  data={[...(benchmark.global_shap_importance || [])].reverse()}
                  layout="vertical"
                  margin={{ left: 30, right: 20 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis type="category" dataKey="label" width={175} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#2563eb" radius={[4, 4, 4, 4]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
