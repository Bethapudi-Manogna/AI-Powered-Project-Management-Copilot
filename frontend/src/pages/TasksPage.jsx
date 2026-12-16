import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  Download,
  Edit3,
  Loader2,
  Plus,
  Search,
  Trash2,
  Upload,
} from "lucide-react";
import { projectsApi, tasksApi } from "../api/client.js";
import { Modal } from "../components/Modal.jsx";
import { StatusBadge } from "../components/StatusBadge.jsx";
import { useToast } from "../context/ToastContext.jsx";

const EMPTY_TASK_FORM = {
  project_id: "",
  task_code: "",
  title: "",
  description: "",
  status: "todo",
  priority: "medium",
  assignee: "",
  start_date: "",
  deadline: "",
  planned_hours: "8",
  progress: 0,
  dependencies: "",
};

export function TasksPage() {
  const { addToast } = useToast();
  const [searchParams] = useSearchParams();

  const [projects, setProjects] = useState([]);
  const [tasks, setTasks] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [filterProject, setFilterProject] = useState(searchParams.get("project_id") || "");
  const [filterStatus, setFilterStatus] = useState("");
  const [filterPriority, setFilterPriority] = useState("");
  const [overdueOnly, setOverdueOnly] = useState(searchParams.get("overdue") === "true");
  const [searchText, setSearchText] = useState("");

  const [taskModalOpen, setTaskModalOpen] = useState(false);
  const [editingTask, setEditingTask] = useState(null);
  const [form, setForm] = useState(EMPTY_TASK_FORM);
  const [savingTask, setSavingTask] = useState(false);
  const [formError, setFormError] = useState("");

  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deletingTask, setDeletingTask] = useState(false);

  const [csvModalOpen, setCsvModalOpen] = useState(false);
  const [csvProjectId, setCsvProjectId] = useState("");
  const [csvFile, setCsvFile] = useState(null);
  const [skipInvalid, setSkipInvalid] = useState(false);
  const [uploadingCsv, setUploadingCsv] = useState(false);
  const [csvErrors, setCsvErrors] = useState([]);
  const [csvGeneralError, setCsvGeneralError] = useState("");

  const loadData = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [projList, taskList] = await Promise.all([
        projectsApi.list(),
        tasksApi.list({
          project_id: filterProject,
          status: filterStatus,
          priority: filterPriority,
          overdue_only: overdueOnly,
          search: searchText,
        }),
      ]);
      setProjects(projList);
      setTasks(taskList);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load tasks.");
    } finally {
      setLoading(false);
    }
  }, [filterProject, filterStatus, filterPriority, overdueOnly, searchText]);

  useEffect(() => {
    const paramProj = searchParams.get("project_id");
    const paramOverdue = searchParams.get("overdue");
    if (paramProj !== null) setFilterProject(paramProj);
    if (paramOverdue !== null) setOverdueOnly(paramOverdue === "true");
  }, [searchParams]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const openCreateTask = () => {
    setEditingTask(null);
    setForm({
      ...EMPTY_TASK_FORM,
      project_id: filterProject || projects[0]?.id || "",
    });
    setFormError("");
    setTaskModalOpen(true);
  };

  const openEditTask = (task) => {
    setEditingTask(task);
    setForm({
      project_id: task.project_id,
      task_code: task.task_code || "",
      title: task.title,
      description: task.description || "",
      status: task.status,
      priority: task.priority,
      assignee: task.assignee || "",
      start_date: task.start_date || "",
      deadline: task.deadline,
      planned_hours: String(task.planned_hours ?? 8),
      progress: task.progress ?? 0,
      dependencies: (task.dependencies || []).join(", "),
    });
    setFormError("");
    setTaskModalOpen(true);
  };

  const handleSaveTask = async (e) => {
    e.preventDefault();
    setFormError("");
    setSavingTask(true);
    const deps = form.dependencies
      .split(/[;,]/)
      .map((item) => item.trim())
      .filter(Boolean);

    const payload = {
      project_id: form.project_id,
      task_code: form.task_code || null,
      title: form.title,
      description: form.description,
      status: form.status,
      priority: form.priority,
      assignee: form.assignee || "Unassigned",
      start_date: form.start_date || null,
      deadline: form.deadline,
      planned_hours: Number(form.planned_hours || 0),
      progress: Number(form.progress || 0),
      dependencies: deps,
    };

    try {
      if (editingTask) {
        const { project_id: _ignored, ...updatePayload } = payload;
        await tasksApi.update(editingTask.id, updatePayload);
        addToast("Task updated.", "success");
      } else {
        await tasksApi.create(payload);
        addToast("Task created.", "success");
      }
      setTaskModalOpen(false);
      await loadData();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Failed to save task.");
    } finally {
      setSavingTask(false);
    }
  };

  const handleDeleteTask = async () => {
    if (!deleteTarget) return;
    setDeletingTask(true);
    try {
      await tasksApi.remove(deleteTarget.id);
      addToast("Task deleted.", "info");
      setDeleteTarget(null);
      await loadData();
    } catch (err) {
      addToast(err instanceof Error ? err.message : "Failed to delete task.", "error");
    } finally {
      setDeletingTask(false);
    }
  };

  const openCsvModal = () => {
    setCsvProjectId(filterProject || projects[0]?.id || "");
    setCsvFile(null);
    setCsvErrors([]);
    setCsvGeneralError("");
    setSkipInvalid(false);
    setCsvModalOpen(true);
  };

  const handleCsvUpload = async (e) => {
    e.preventDefault();
    if (!csvProjectId || !csvFile) {
      setCsvGeneralError("Please select both a target project and a .csv file.");
      return;
    }
    setUploadingCsv(true);
    setCsvErrors([]);
    setCsvGeneralError("");

    try {
      const result = await tasksApi.uploadCsv(csvProjectId, csvFile, skipInvalid);
      addToast(
        `Imported ${result.inserted_count} task(s)${
          result.skipped_count ? ` (${result.skipped_count} skipped)` : ""
        }.`,
        "success"
      );
      setCsvModalOpen(false);
      await loadData();
    } catch (err) {
      setCsvGeneralError(err instanceof Error ? err.message : "CSV upload failed.");
      if (err?.detail?.errors && Array.isArray(err.detail.errors)) {
        setCsvErrors(err.detail.errors);
      }
    } finally {
      setUploadingCsv(false);
    }
  };

  return (
    <div>
      <div className="card-header" style={{ marginBottom: "1rem" }}>
        <div>
          <h3 className="card-title" style={{ fontSize: "1.18rem" }}>
            Tasks & CSV Batch Import
          </h3>
          <span style={{ fontSize: "0.84rem", color: "#64748b" }}>
            Manage deadlines, priorities, assignees, dependencies, and progress
          </span>
        </div>

        <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={openCsvModal}
            disabled={projects.length === 0}
          >
            <Upload size={16} />
            <span>Upload CSV</span>
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={openCreateTask}
            disabled={projects.length === 0}
          >
            <Plus size={16} />
            <span>New Task</span>
          </button>
        </div>
      </div>

      {projects.length === 0 && !loading && (
        <div className="alert alert-info">
          <span>
            Create a project first in <Link to="/projects" style={{ textDecoration: "underline" }}>Projects</Link> before adding or importing tasks.
          </span>
        </div>
      )}

      <div className="card" style={{ marginBottom: "1rem" }}>
        <div className="form-grid" style={{ alignItems: "end" }}>
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="filter-project">Project</label>
            <select
              id="filter-project"
              className="select"
              value={filterProject}
              onChange={(e) => setFilterProject(e.target.value)}
            >
              <option value="">All Projects</option>
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>

          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="filter-status">Status</label>
            <select
              id="filter-status"
              className="select"
              value={filterStatus}
              onChange={(e) => setFilterStatus(e.target.value)}
            >
              <option value="">All Statuses</option>
              <option value="todo">To Do</option>
              <option value="in_progress">In Progress</option>
              <option value="blocked">Blocked</option>
              <option value="completed">Completed</option>
            </select>
          </div>

          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="filter-priority">Priority</label>
            <select
              id="filter-priority"
              className="select"
              value={filterPriority}
              onChange={(e) => setFilterPriority(e.target.value)}
            >
              <option value="">All Priorities</option>
              <option value="low">Low</option>
              <option value="medium">Medium</option>
              <option value="high">High</option>
              <option value="critical">Critical</option>
            </select>
          </div>

          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="filter-search">Search</label>
            <div style={{ position: "relative" }}>
              <Search
                size={15}
                color="#64748b"
                style={{ position: "absolute", left: "10px", top: "11px" }}
              />
              <input
                id="filter-search"
                className="input"
                style={{ paddingLeft: "2rem" }}
                placeholder="Title, code, assignee..."
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
              />
            </div>
          </div>

          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: "0.5rem",
              fontSize: "0.88rem",
              fontWeight: 500,
              paddingBottom: "0.45rem",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={overdueOnly}
              onChange={(e) => setOverdueOnly(e.target.checked)}
            />
            Overdue tasks only
          </label>
        </div>
      </div>

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {loading ? (
        <div className="loading-box">
          <Loader2 size={22} className="spin" />
          <span>Loading tasks...</span>
        </div>
      ) : tasks.length === 0 ? (
        <div className="card" style={{ textAlign: "center", padding: "2.25rem 1.5rem" }}>
          <p style={{ margin: 0, color: "#64748b" }}>
            No tasks match the current filters.
          </p>
        </div>
      ) : (
        <div className="card">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Task</th>
                  <th>Status</th>
                  <th>Priority</th>
                  <th>Assignee</th>
                  <th>Deadline</th>
                  <th>Dependencies</th>
                  <th>Progress</th>
                  <th style={{ textAlign: "right" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {tasks.map((task) => (
                  <tr
                    key={task.id}
                    style={task.is_overdue ? { background: "#fff5f5" } : undefined}
                  >
                    <td>
                      <div style={{ fontWeight: 600 }}>
                        <span style={{ color: "#64748b", fontWeight: 500, marginRight: "0.35rem" }}>
                          [{task.task_code}]
                        </span>
                        {task.title}
                      </div>
                      <div style={{ fontSize: "0.78rem", color: "#64748b" }}>
                        {task.project_name} · {task.planned_hours}h planned
                      </div>
                    </td>
                    <td>
                      <StatusBadge value={task.status} />
                    </td>
                    <td>
                      <StatusBadge value={task.priority} />
                    </td>
                    <td>{task.assignee}</td>
                    <td>
                      <div>{task.deadline}</div>
                      {task.is_overdue ? (
                        <span className="badge badge-red" style={{ marginTop: "0.2rem" }}>
                          <AlertTriangle size={12} />
                          {Math.abs(task.days_remaining)}d overdue
                        </span>
                      ) : task.status !== "completed" && task.days_remaining <= 3 ? (
                        <span className="badge badge-amber" style={{ marginTop: "0.2rem" }}>
                          Due in {task.days_remaining}d
                        </span>
                      ) : null}
                    </td>
                    <td>
                      {task.dependencies.length === 0 ? (
                        <span style={{ color: "#94a3b8" }}>None</span>
                      ) : (
                        <div style={{ display: "flex", gap: "0.25rem", flexWrap: "wrap" }}>
                          {task.dependencies.map((dep) => (
                            <span key={dep} className="badge badge-slate">
                              {dep}
                            </span>
                          ))}
                        </div>
                      )}
                    </td>
                    <td style={{ minWidth: "120px" }}>
                      <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.2rem" }}>
                        {task.progress}%
                      </div>
                      <div className="progress-track">
                        <div
                          className="progress-fill"
                          style={{
                            width: `${task.progress}%`,
                            background: task.is_overdue ? "#dc2626" : "#2563eb",
                          }}
                        />
                      </div>
                    </td>
                    <td style={{ textAlign: "right" }}>
                      <div style={{ display: "inline-flex", gap: "0.35rem" }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => openEditTask(task)}
                          aria-label={`Edit ${task.title}`}
                        >
                          <Edit3 size={14} />
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          onClick={() => setDeleteTarget(task)}
                          aria-label={`Delete ${task.title}`}
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Create/Edit Task Modal */}
      <Modal
        open={taskModalOpen}
        title={editingTask ? "Edit Task" : "Create Task"}
        onClose={() => setTaskModalOpen(false)}
      >
        {formError && (
          <div className="alert alert-error">
            <AlertCircle size={17} />
            <span>{formError}</span>
          </div>
        )}
        <form onSubmit={handleSaveTask}>
          <div className="form-grid">
            <div className="field">
              <label htmlFor="task-proj">Project</label>
              <select
                id="task-proj"
                className="select"
                required
                disabled={Boolean(editingTask)}
                value={form.project_id}
                onChange={(e) => setForm({ ...form, project_id: e.target.value })}
              >
                <option value="">Select project...</option>
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="task-code">Task Code (optional)</label>
              <input
                id="task-code"
                className="input"
                placeholder="e.g., TASK-101"
                value={form.task_code}
                onChange={(e) => setForm({ ...form, task_code: e.target.value })}
              />
            </div>
          </div>

          <div className="field">
            <label htmlFor="task-title">Task Title</label>
            <input
              id="task-title"
              className="input"
              required
              minLength={2}
              value={form.title}
              onChange={(e) => setForm({ ...form, title: e.target.value })}
              placeholder="e.g., Implement JWT Auth Guard"
            />
          </div>

          <div className="field">
            <label htmlFor="task-desc">Description</label>
            <textarea
              id="task-desc"
              className="textarea"
              rows={2}
              value={form.description}
              onChange={(e) => setForm({ ...form, description: e.target.value })}
            />
          </div>

          <div className="form-grid">
            <div className="field">
              <label htmlFor="task-status">Status</label>
              <select
                id="task-status"
                className="select"
                value={form.status}
                onChange={(e) => setForm({ ...form, status: e.target.value })}
              >
                <option value="todo">To Do</option>
                <option value="in_progress">In Progress</option>
                <option value="blocked">Blocked</option>
                <option value="completed">Completed</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="task-priority">Priority</label>
              <select
                id="task-priority"
                className="select"
                value={form.priority}
                onChange={(e) => setForm({ ...form, priority: e.target.value })}
              >
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high">High</option>
                <option value="critical">Critical</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="task-assignee">Assignee</label>
              <input
                id="task-assignee"
                className="input"
                placeholder="e.g., Alice"
                value={form.assignee}
                onChange={(e) => setForm({ ...form, assignee: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor="task-hours">Planned Hours</label>
              <input
                id="task-hours"
                className="input"
                type="number"
                min={0}
                step="0.5"
                value={form.planned_hours}
                onChange={(e) => setForm({ ...form, planned_hours: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor="task-start">Start Date</label>
              <input
                id="task-start"
                className="input"
                type="date"
                value={form.start_date}
                onChange={(e) => setForm({ ...form, start_date: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor="task-deadline">Deadline</label>
              <input
                id="task-deadline"
                className="input"
                type="date"
                required
                value={form.deadline}
                onChange={(e) => setForm({ ...form, deadline: e.target.value })}
              />
            </div>
          </div>

          <div className="field">
            <label htmlFor="task-progress">Progress: {form.progress}%</label>
            <input
              id="task-progress"
              type="range"
              min={0}
              max={100}
              value={form.progress}
              onChange={(e) => setForm({ ...form, progress: Number(e.target.value) })}
            />
          </div>

          <div className="field">
            <label htmlFor="task-deps">Dependencies (comma or semicolon separated codes)</label>
            <input
              id="task-deps"
              className="input"
              placeholder="e.g., TASK-101, TASK-102"
              value={form.dependencies}
              onChange={(e) => setForm({ ...form, dependencies: e.target.value })}
            />
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", gap: "0.6rem" }}>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => setTaskModalOpen(false)}
            >
              Cancel
            </button>
            <button type="submit" className="btn btn-primary" disabled={savingTask}>
              {savingTask && <Loader2 size={15} className="spin" />}
              <span>{savingTask ? "Saving..." : editingTask ? "Update Task" : "Create Task"}</span>
            </button>
          </div>
        </form>
      </Modal>

      {/* CSV Upload Modal */}
      <Modal
        open={csvModalOpen}
        title="Upload Tasks CSV"
        onClose={() => setCsvModalOpen(false)}
      >
        <div className="alert alert-info" style={{ justifyContent: "space-between", alignItems: "center" }}>
          <span>Required columns: <strong>title</strong>, <strong>deadline</strong> (YYYY-MM-DD).</span>
          <a href={tasksApi.templateUrl} className="btn btn-secondary btn-sm">
            <Download size={14} />
            <span>Sample CSV</span>
          </a>
        </div>

        {csvGeneralError && (
          <div className="alert alert-error">
            <AlertCircle size={17} />
            <span>{csvGeneralError}</span>
          </div>
        )}

        {csvErrors.length > 0 && (
          <div className="table-wrap" style={{ maxHeight: "200px", marginBottom: "1rem" }}>
            <table>
              <thead>
                <tr>
                  <th>Row</th>
                  <th>Field</th>
                  <th>Validation Error</th>
                </tr>
              </thead>
              <tbody>
                {csvErrors.map((err, idx) => (
                  <tr key={`${err.row}-${err.field}-${idx}`}>
                    <td>{err.row}</td>
                    <td><code>{err.field}</code></td>
                    <td style={{ color: "#b91c1c" }}>{err.message}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <form onSubmit={handleCsvUpload}>
          <div className="field">
            <label htmlFor="csv-project">Target Project</label>
            <select
              id="csv-project"
              className="select"
              required
              value={csvProjectId}
              onChange={(e) => setCsvProjectId(e.target.value)}
            >
              <option value="">Select project...</option>
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="csv-file">CSV File (.csv, max 5 MB)</label>
            <input
              id="csv-file"
              className="input"
              type="file"
              accept=".csv,text/csv"
              required
              onChange={(e) => setCsvFile(e.target.files?.[0] || null)}
            />
          </div>

          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: "0.5rem",
              fontSize: "0.86rem",
              marginBottom: "1rem",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={skipInvalid}
              onChange={(e) => setSkipInvalid(e.target.checked)}
            />
            Import valid rows even if some rows fail validation
          </label>

          <div style={{ display: "flex", justifyContent: "flex-end", gap: "0.6rem" }}>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => setCsvModalOpen(false)}
            >
              Cancel
            </button>
            <button type="submit" className="btn btn-primary" disabled={uploadingCsv}>
              {uploadingCsv && <Loader2 size={15} className="spin" />}
              <span>{uploadingCsv ? "Validating & Uploading..." : "Upload CSV"}</span>
            </button>
          </div>
        </form>
      </Modal>
      {/* Delete Task Confirmation Modal */}
      <Modal
        open={Boolean(deleteTarget)}
        title="Delete Task"
        onClose={() => setDeleteTarget(null)}
      >
        <p style={{ marginTop: 0 }}>
          Are you sure you want to delete task{" "}
          <strong>
            [{deleteTarget?.task_code}] {deleteTarget?.title}
          </strong>
          ? This action cannot be undone.
        </p>
        <div style={{ display: "flex", justifyContent: "flex-end", gap: "0.6rem" }}>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => setDeleteTarget(null)}
          >
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-danger"
            onClick={handleDeleteTask}
            disabled={deletingTask}
          >
            {deletingTask ? "Deleting..." : "Confirm Delete"}
          </button>
        </div>
      </Modal>
    </div>
  );
}
