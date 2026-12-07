import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  BookOpen,
  Eye,
  FileText,
  Lightbulb,
  Loader2,
  Search,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { documentsApi, projectsApi, ragApi } from "../api/client.js";
import { Modal } from "../components/Modal.jsx";
import { useToast } from "../context/ToastContext.jsx";

export function DocumentsPage() {
  const { addToast } = useToast();
  const [projects, setProjects] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [filterProject, setFilterProject] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  // Upload state
  const [uploadProject, setUploadProject] = useState("");
  const [pdfFile, setPdfFile] = useState(null);
  const [uploading, setUploading] = useState(false);

  // Chunk preview modal
  const [detailDoc, setDetailDoc] = useState(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  // Hybrid RAG Q&A state
  const [question, setQuestion] = useState("");
  const [retrievalMode, setRetrievalMode] = useState("hybrid");
  const [asking, setAsking] = useState(false);
  const [qaResult, setQaResult] = useState(null);

  // Project insights state
  const [insights, setInsights] = useState(null);
  const [loadingInsights, setLoadingInsights] = useState(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [projList, docList] = await Promise.all([
        projectsApi.list(),
        documentsApi.list(filterProject),
      ]);
      setProjects(projList);
      setDocuments(docList);
      if (projList.length > 0) {
        setUploadProject((prev) => prev || projList[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load documents.");
    } finally {
      setLoading(false);
    }
  }, [filterProject]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!uploadProject || !pdfFile) {
      addToast("Select a target project and PDF file first.", "error");
      return;
    }
    setUploading(true);
    setError("");
    try {
      const doc = await documentsApi.upload(uploadProject, pdfFile);
      addToast(
        `Indexed "${doc.filename}" (${doc.page_count} page(s), ${doc.chunk_count} chunk(s)).`,
        "success"
      );
      setPdfFile(null);
      e.target.reset();
      await loadData();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "PDF upload failed.";
      setError(msg);
      addToast(msg, "error");
    } finally {
      setUploading(false);
    }
  };

  const handleInspect = async (docId) => {
    setLoadingDetail(true);
    try {
      const data = await documentsApi.detail(docId);
      setDetailDoc(data);
    } catch (err) {
      addToast(err instanceof Error ? err.message : "Failed to load chunks.", "error");
    } finally {
      setLoadingDetail(false);
    }
  };

  const handleDelete = async (doc) => {
    try {
      await documentsApi.remove(doc.id);
      addToast(`Deleted "${doc.filename}".`, "info");
      await loadData();
    } catch (err) {
      addToast(err instanceof Error ? err.message : "Delete failed.", "error");
    }
  };

  const handleAsk = async (e) => {
    e.preventDefault();
    if (!question.trim()) return;
    setAsking(true);
    setError("");
    try {
      const res = await ragApi.ask({
        question: question.trim(),
        project_id: filterProject || null,
        mode: retrievalMode,
        top_k: 5,
      });
      setQaResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "RAG query failed.");
    } finally {
      setAsking(false);
    }
  };

  const handleGenerateInsights = async () => {
    const targetPid = filterProject || uploadProject || projects[0]?.id;
    if (!targetPid) return;
    setLoadingInsights(true);
    setError("");
    try {
      const data = await ragApi.projectInsights(targetPid);
      setInsights(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate project insights.");
    } finally {
      setLoadingInsights(false);
    }
  };

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <div>
          <h3 className="card-title" style={{ fontSize: "1.18rem", display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <FileText size={20} color="#2563eb" />
            Documents & Hybrid RAG (BM25 + ChromaDB + RRF)
          </h3>
          <span style={{ fontSize: "0.84rem", color: "#64748b" }}>
            Upload project PDFs, inspect page-anchored chunks, and ask questions with source citations
          </span>
        </div>

        <select
          className="select"
          aria-label="Filter documents by project"
          style={{ width: "230px" }}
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

      {projects.length === 0 && !loading && (
        <div className="alert alert-info">
          <span>
            Create a project in <Link to="/projects" style={{ textDecoration: "underline" }}>Projects</Link> before uploading PDF documents.
          </span>
        </div>
      )}

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {/* Upload Form */}
      <div className="card">
        <h4 className="card-title" style={{ marginBottom: "0.85rem" }}>
          Upload & Index PDF Document
        </h4>
        <form onSubmit={handleUpload} className="form-grid" style={{ alignItems: "end" }}>
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="doc-proj">Target Project</label>
            <select
              id="doc-proj"
              className="select"
              required
              disabled={projects.length === 0}
              value={uploadProject}
              onChange={(e) => setUploadProject(e.target.value)}
            >
              {projects.length === 0 && <option value="">No projects available</option>}
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>

          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="doc-file">PDF File (.pdf, max 15 MB)</label>
            <input
              id="doc-file"
              className="input"
              type="file"
              accept=".pdf,application/pdf"
              required
              disabled={projects.length === 0}
              onChange={(e) => setPdfFile(e.target.files?.[0] || null)}
            />
          </div>

          <button
            type="submit"
            className="btn btn-primary"
            disabled={uploading || projects.length === 0}
          >
            {uploading ? <Loader2 size={16} className="spin" /> : <Upload size={16} />}
            <span>{uploading ? "Extracting & Indexing..." : "Upload & Index PDF"}</span>
          </button>
        </form>
      </div>

      {/* Uploaded Documents List */}
      <div className="card">
        <div className="card-header">
          <h4 className="card-title">Indexed Documents ({documents.length})</h4>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleGenerateInsights}
            disabled={loadingInsights || projects.length === 0}
          >
            {loadingInsights ? <Loader2 size={14} className="spin" /> : <Lightbulb size={14} />}
            <span>Generate Evidence-Based Project Insights</span>
          </button>
        </div>

        {loading ? (
          <div className="loading-box">
            <Loader2 size={20} className="spin" />
            <span>Loading documents...</span>
          </div>
        ) : documents.length === 0 ? (
          <p style={{ color: "#64748b", margin: 0 }}>
            No PDFs uploaded in this scope yet. Upload a project charter, requirements spec, or risk plan above.
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Filename</th>
                  <th>Project</th>
                  <th>Pages</th>
                  <th>Chunks</th>
                  <th>Size</th>
                  <th style={{ textAlign: "right" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((doc) => (
                  <tr key={doc.id}>
                    <td style={{ fontWeight: 600 }}>{doc.filename}</td>
                    <td>{doc.project_name}</td>
                    <td>{doc.page_count}</td>
                    <td>{doc.chunk_count}</td>
                    <td>{(doc.file_size_bytes / 1024).toFixed(1)} KB</td>
                    <td style={{ textAlign: "right" }}>
                      <div style={{ display: "inline-flex", gap: "0.4rem" }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => handleInspect(doc.id)}
                          disabled={loadingDetail}
                        >
                          <Eye size={14} />
                          <span>Chunks</span>
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          onClick={() => handleDelete(doc)}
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
        )}
      </div>

      {/* Evidence-Based Insights Panel */}
      {insights && (
        <div className="card">
          <div className="card-header">
            <h4 className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
              <Sparkles size={17} color="#2563eb" />
              Evidence-Based Insights — {insights.project_name}
            </h4>
            <span className="badge badge-blue">
              {insights.answer_mode === "gemini" ? "Gemini Grounded" : "Extractive Evidence"}
            </span>
          </div>
          <p style={{ marginTop: 0, whiteSpace: "pre-line", color: "#1e293b", fontSize: "0.9rem" }}>
            {insights.summary}
          </p>
          <div style={{ display: "grid", gap: "0.65rem" }}>
            {insights.insights.map((ins, i) => (
              <div
                key={`${ins.title}-${i}`}
                style={{
                  border: "1px solid #e2e8f0",
                  borderRadius: "8px",
                  padding: "0.8rem",
                  background: "#f8fafc",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", gap: "0.5rem" }}>
                  <strong>{ins.title}</strong>
                  <span className="badge badge-slate">{ins.category}</span>
                </div>
                <p style={{ margin: "0.3rem 0", fontSize: "0.87rem" }}>{ins.insight}</p>
                <div style={{ fontSize: "0.82rem", color: "#2563eb" }}>
                  Recommendation: {ins.recommendation}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Hybrid RAG Q&A Panel */}
      <div className="card">
        <h4 className="card-title" style={{ marginBottom: "0.85rem", display: "flex", alignItems: "center", gap: "0.45rem" }}>
          <BookOpen size={17} color="#2563eb" />
          Ask Uploaded Documents (Hybrid RAG with Citations)
        </h4>
        <form onSubmit={handleAsk} style={{ display: "flex", gap: "0.65rem", flexWrap: "wrap", marginBottom: "1rem" }}>
          <input
            className="input"
            style={{ flex: "1 1 300px" }}
            placeholder="Ask about deliverables, milestones, constraints, or risks in your PDFs..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            required
          />
          <select
            className="select"
            style={{ width: "210px" }}
            value={retrievalMode}
            onChange={(e) => setRetrievalMode(e.target.value)}
            aria-label="Retrieval mode"
          >
            <option value="hybrid">Hybrid (BM25 + Semantic RRF)</option>
            <option value="bm25">BM25 Keyword Only</option>
            <option value="semantic">ChromaDB Semantic Only</option>
          </select>
          <button type="submit" className="btn btn-primary" disabled={asking}>
            {asking ? <Loader2 size={15} className="spin" /> : <Search size={15} />}
            <span>{asking ? "Searching..." : "Ask Documents"}</span>
          </button>
        </form>

        {qaResult && (
          <div style={{ display: "grid", gap: "0.9rem" }}>
            <div style={{ background: "#f8fafc", border: "1px solid #e2e8f0", borderRadius: "8px", padding: "1rem" }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.5rem" }}>
                <strong style={{ fontSize: "0.9rem" }}>Answer</strong>
                <span className="badge badge-blue">
                  {qaResult.answer_mode === "gemini" ? "Gemini 2.5 Flash" : "Extractive Evidence"} · {qaResult.retrieval_mode.toUpperCase()}
                </span>
              </div>
              <div style={{ whiteSpace: "pre-line", fontSize: "0.9rem", color: "#0f172a" }}>
                {qaResult.answer}
              </div>
            </div>

            {qaResult.citations.length > 0 && (
              <div>
                <h5 style={{ margin: "0 0 0.5rem", fontSize: "0.86rem" }}>
                  Page-Level Citations ({qaResult.citations.length})
                </h5>
                <div style={{ display: "grid", gap: "0.5rem" }}>
                  {qaResult.retrieved_chunks.map((ch) => (
                    <div
                      key={ch.chunk_id}
                      style={{
                        border: "1px solid #e2e8f0",
                        borderRadius: "8px",
                        padding: "0.65rem 0.85rem",
                        fontSize: "0.84rem",
                      }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", gap: "0.5rem", marginBottom: "0.25rem", flexWrap: "wrap" }}>
                        <span className="badge badge-blue">
                          [{ch.filename}, p.{ch.page_number}]
                        </span>
                        <span style={{ color: "#64748b", fontSize: "0.76rem" }}>
                          RRF: {ch.rrf_score}
                          {ch.bm25_rank ? ` · BM25 #${ch.bm25_rank} (${ch.bm25_score})` : ""}
                          {ch.semantic_rank ? ` · Semantic #${ch.semantic_rank} (${ch.semantic_score})` : ""}
                        </span>
                      </div>
                      <div style={{ color: "#334155" }}>{ch.text}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      <Modal
        open={Boolean(detailDoc)}
        title={detailDoc ? `Extracted Chunks — ${detailDoc.filename}` : "Document Chunks"}
        onClose={() => setDetailDoc(null)}
      >
        {detailDoc && (
          <div style={{ display: "grid", gap: "0.65rem" }}>
            <div style={{ fontSize: "0.82rem", color: "#64748b" }}>
              Pages: {detailDoc.page_count} · Chunks: {detailDoc.chunk_count} · SHA-256:{" "}
              <code>{detailDoc.sha256.slice(0, 14)}...</code>
            </div>
            {detailDoc.chunks_preview.map((ch) => (
              <div
                key={ch.chunk_id}
                style={{
                  border: "1px solid #e2e8f0",
                  borderRadius: "8px",
                  padding: "0.65rem",
                  fontSize: "0.84rem",
                }}
              >
                <div style={{ fontWeight: 600, marginBottom: "0.25rem", color: "#2563eb" }}>
                  Page {ch.page_number} · Chunk #{ch.chunk_index} ({ch.char_count} chars)
                </div>
                <div style={{ color: "#334155" }}>{ch.text}</div>
              </div>
            ))}
          </div>
        )}
      </Modal>
    </div>
  );
}
