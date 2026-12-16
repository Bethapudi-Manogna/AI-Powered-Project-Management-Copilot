import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  Edit3,
  FolderKanban,
  Loader2,
  Plus,
  Trash2,
} from "lucide-react";
import { projectsApi } from "../api/client.js";
import { Modal } from "../components/Modal.jsx";
import { StatusBadge } from "../components/StatusBadge.jsx";
import { useToast } from "../context/ToastContext.jsx";

const EMPTY_FORM = {
  name: "",
  description: "",
  status: "active",
  start_date: "",
  target_end_date: "",
  budget: "",
};

export function ProjectsPage() {
  const { addToast } = useToast();
  const [projects, setProjects] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [modalOpen, setModalOpen] = useState(false);
  const [editingProject, setEditingProject] = useState(null);
  const [form, setForm] = useState(EMPTY_FORM);
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState("");

  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deleting, setDeleting] = useState(false);

  const loadProjects = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const data = await projectsApi.list();
      setProjects(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load projects.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadProjects();
  }, [loadProjects]);

  const openCreateModal = () => {
    setEditingProject(null);
    setForm(EMPTY_FORM);
    setFormError("");
    setModalOpen(true);
  };

  const openEditModal = (project) => {
    setEditingProject(project);
    setForm({
      name: project.name,
      description: project.description || "",
      status: project.status,
      start_date: project.start_date || "",
      target_end_date: project.target_end_date || "",
      budget: project.budget ?? "",
    });
    setFormError("");
    setModalOpen(true);
  };

  const handleSave = async (e) => {
    e.preventDefault();
    setFormError("");
    setSaving(true);
    const payload = {
      name: form.name,
      description: form.description,
      status: form.status,
      start_date: form.start_date || null,
      target_end_date: form.target_end_date || null,
      budget: form.budget === "" ? null : Number(form.budget),
    };
    try {
      if (editingProject) {
        await projectsApi.update(editingProject.id, payload);
        addToast("Project updated.", "success");
      } else {
        await projectsApi.create(payload);
        addToast("Project created.", "success");
      }
      setModalOpen(false);
      await loadProjects();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Failed to save project.");
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    try {
      const res = await projectsApi.remove(deleteTarget.id);
      addToast(
        `Project deleted (${res.deleted_tasks_count} associated task(s) removed).`,
        "info"
      );
      setDeleteTarget(null);
      await loadProjects();
    } catch (err) {
      addToast(err instanceof Error ? err.message : "Delete failed.", "error");
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div>
      <div className="card-header" style={{ marginBottom: "1rem" }}>
        <div>
          <h3 className="card-title" style={{ fontSize: "1.18rem" }}>
            Projects
          </h3>
          <span style={{ fontSize: "0.84rem", color: "#64748b" }}>
            Create, monitor, edit, and organize your project portfolios
          </span>
        </div>
        <button type="button" className="btn btn-primary" onClick={openCreateModal}>
          <Plus size={16} />
          <span>New Project</span>
        </button>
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
          <span>Loading projects...</span>
        </div>
      ) : projects.length === 0 ? (
        <div className="card" style={{ textAlign: "center", padding: "2.5rem 1.5rem" }}>
          <FolderKanban size={34} color="#64748b" style={{ marginBottom: "0.5rem" }} />
          <h4 style={{ margin: "0 0 0.4rem" }}>No projects created yet</h4>
          <p style={{ margin: "0 0 1rem", color: "#64748b" }}>
            Click &ldquo;New Project&rdquo; to set up your first workspace.
          </p>
          <button type="button" className="btn btn-primary" onClick={openCreateModal}>
            <Plus size={16} />
            <span>Create Project</span>
          </button>
        </div>
      ) : (
        <div className="card">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Project</th>
                  <th>Status</th>
                  <th>Schedule</th>
                  <th>Tasks</th>
                  <th>Progress</th>
                  <th style={{ textAlign: "right" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {projects.map((proj) => (
                  <tr key={proj.id}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{proj.name}</div>
                      {proj.description && (
                        <div style={{ fontSize: "0.8rem", color: "#64748b", maxWidth: "320px" }}>
                          {proj.description}
                        </div>
                      )}
                    </td>
                    <td>
                      <StatusBadge value={proj.status} />
                    </td>
                    <td style={{ fontSize: "0.82rem", color: "#475569" }}>
                      {proj.start_date || "—"} → {proj.target_end_date || "—"}
                      {proj.budget !== null && proj.budget !== undefined && (
                        <div style={{ color: "#64748b" }}>
                          Budget: ${Number(proj.budget).toLocaleString()}
                        </div>
                      )}
                    </td>
                    <td>
                      <div>
                        {proj.completed_tasks}/{proj.task_count} done
                      </div>
                      {proj.overdue_tasks > 0 && (
                        <span className="badge badge-red" style={{ marginTop: "0.2rem" }}>
                          {proj.overdue_tasks} overdue
                        </span>
                      )}
                    </td>
                    <td style={{ minWidth: "130px" }}>
                      <div style={{ fontSize: "0.82rem", fontWeight: 600, marginBottom: "0.25rem" }}>
                        {proj.avg_progress}%
                      </div>
                      <div className="progress-track">
                        <div
                          className="progress-fill"
                          style={{ width: `${proj.avg_progress}%` }}
                        />
                      </div>
                    </td>
                    <td style={{ textAlign: "right" }}>
                      <div style={{ display: "inline-flex", gap: "0.4rem" }}>
                        <Link
                          to={`/tasks?project_id=${proj.id}`}
                          className="btn btn-secondary btn-sm"
                        >
                          Tasks
                        </Link>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => openEditModal(proj)}
                          aria-label={`Edit ${proj.name}`}
                        >
                          <Edit3 size={14} />
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          onClick={() => setDeleteTarget(proj)}
                          aria-label={`Delete ${proj.name}`}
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

      <Modal
        open={modalOpen}
        title={editingProject ? "Edit Project" : "Create New Project"}
        onClose={() => setModalOpen(false)}
      >
        {formError && (
          <div className="alert alert-error">
            <AlertCircle size={17} />
            <span>{formError}</span>
          </div>
        )}
        <form onSubmit={handleSave}>
          <div className="field">
            <label htmlFor="proj-name">Project Name</label>
            <input
              id="proj-name"
              className="input"
              required
              minLength={2}
              value={form.name}
              onChange={(e) => setForm({ ...form, name: e.target.value })}
              placeholder="e.g., Enterprise ERP Migration"
            />
          </div>

          <div className="field">
            <label htmlFor="proj-desc">Description</label>
            <textarea
              id="proj-desc"
              className="textarea"
              rows={3}
              value={form.description}
              onChange={(e) => setForm({ ...form, description: e.target.value })}
              placeholder="Objectives, milestones, and scope summary"
            />
          </div>

          <div className="form-grid">
            <div className="field">
              <label htmlFor="proj-status">Status</label>
              <select
                id="proj-status"
                className="select"
                value={form.status}
                onChange={(e) => setForm({ ...form, status: e.target.value })}
              >
                <option value="planning">Planning</option>
                <option value="active">Active</option>
                <option value="on_hold">On Hold</option>
                <option value="completed">Completed</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="proj-budget">Budget (USD, optional)</label>
              <input
                id="proj-budget"
                className="input"
                type="number"
                min={0}
                step="0.01"
                value={form.budget}
                onChange={(e) => setForm({ ...form, budget: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor="proj-start">Start Date</label>
              <input
                id="proj-start"
                className="input"
                type="date"
                value={form.start_date}
                onChange={(e) => setForm({ ...form, start_date: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor="proj-end">Target End Date</label>
              <input
                id="proj-end"
                className="input"
                type="date"
                value={form.target_end_date}
                onChange={(e) => setForm({ ...form, target_end_date: e.target.value })}
              />
            </div>
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", gap: "0.6rem", marginTop: "1rem" }}>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => setModalOpen(false)}
            >
              Cancel
            </button>
            <button type="submit" className="btn btn-primary" disabled={saving}>
              {saving && <Loader2 size={15} className="spin" />}
              <span>{saving ? "Saving..." : editingProject ? "Update Project" : "Create Project"}</span>
            </button>
          </div>
        </form>
      </Modal>

      <Modal
        open={Boolean(deleteTarget)}
        title="Delete Project"
        onClose={() => setDeleteTarget(null)}
      >
        <p style={{ marginTop: 0 }}>
          Are you sure you want to delete <strong>{deleteTarget?.name}</strong>? This will
          permanently remove all <strong>{deleteTarget?.task_count || 0}</strong> task(s),
          uploaded PDF documents, text chunks, and vector embeddings inside this project.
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
            onClick={handleDelete}
            disabled={deleting}
          >
            {deleting ? "Deleting..." : "Confirm Delete"}
          </button>
        </div>
      </Modal>
    </div>
  );
}
