import { useCallback, useEffect, useState } from "react";
import { Bot, ChevronDown, ChevronUp, Lightbulb, Loader2, RotateCcw, Send, SlidersHorizontal, Sparkles, Trash2 } from "lucide-react";
import { chatApi, projectsApi } from "../api/client.js";
import { ExpandableSources } from "../components/ExpandableSources.jsx";
import { MarkdownContent } from "../components/MarkdownContent.jsx";
import { useToast } from "../context/ToastContext.jsx";
import { cleanRecommendationRationale, sanitizeUserFacingText } from "../utils/textSanitizer.js";

function createSessionId() {
  return Math.random().toString(36).slice(2, 14);
}

const QUICK_PROMPTS = [
  "Summarize our current project progress, overdue tasks, and key risks.",
  "What risks, constraints, or deliverables are mentioned in our project documents?",
  "Which tasks should our team prioritize this week?",
];

export function CopilotPage() {
  const { addToast } = useToast();
  const [projects, setProjects] = useState([]);
  const [projectId, setProjectId] = useState("");
  const [retrievalMode, setRetrievalMode] = useState("hybrid");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [sessionId, setSessionId] = useState(() => createSessionId());
  const [history, setHistory] = useState([]);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(true);
  const [sending, setSending] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [latestSnapshot, setLatestSnapshot] = useState(null);

  const loadInitial = useCallback(async () => {
    setLoading(true);
    try {
      const [projList, hist] = await Promise.all([
        projectsApi.list(),
        chatApi.history(projectId),
      ]);
      setProjects(projList);
      setHistory(hist);
    } catch (err) {
      addToast(err instanceof Error ? err.message : "Failed to load assistant history.", "error");
    } finally {
      setLoading(false);
    }
  }, [projectId, addToast]);

  useEffect(() => {
    loadInitial();
  }, [loadInitial]);

  const sendMessage = async (textToSend) => {
    const clean = (textToSend ?? message).trim();
    if (!clean) return;
    setSending(true);
    try {
      const res = await chatApi.ask({
        message: clean,
        project_id: projectId || null,
        retrieval_mode: retrievalMode,
        top_k: 5,
        session_id: sessionId,
      });
      setMessage("");
      setLatestSnapshot({
        dashboard: res.dashboard_snapshot,
        ml: res.ml_snapshot,
        shap: res.shap_highlights,
        recs: res.recommendations,
      });
      setHistory((prev) => [
        ...prev,
        {
          id: `${Date.now()}`,
          session_id: res.session_id,
          project_id: res.project_id,
          message: res.message,
          answer: res.answer,
          answer_mode: res.answer_mode,
          citations: res.citations,
          shap_highlights: res.shap_highlights,
          recommendations: res.recommendations,
          created_at: res.created_at,
        },
      ]);
    } catch (err) {
      addToast(err instanceof Error ? err.message : "Copilot query failed.", "error");
    } finally {
      setSending(false);
    }
  };

  const handleClearHistory = async () => {
    setClearing(true);
    try {
      await chatApi.clearHistory(projectId);
      setHistory([]);
      setLatestSnapshot(null);
      setSessionId(createSessionId());
      addToast("Conversation history cleared.", "info");
    } catch (err) {
      addToast(err instanceof Error ? err.message : "Failed to clear chat history.", "error");
    } finally {
      setClearing(false);
    }
  };

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <div>
          <h3 className="card-title" style={{ fontSize: "1.18rem", display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <Bot size={20} color="#2563eb" />
            AI Project Assistant
          </h3>
          <span style={{ fontSize: "0.84rem", color: "#64748b" }}>
            Combines live project tasks and schedules with your uploaded baseline documents
          </span>
        </div>

        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap", alignItems: "center" }}>
          <select
            className="select"
            aria-label="Project context"
            style={{ width: "210px" }}
            value={projectId}
            onChange={(e) => setProjectId(e.target.value)}
          >
            <option value="">All Projects (Portfolio)</option>
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            aria-expanded={showAdvanced}
            onClick={() => setShowAdvanced((prev) => !prev)}
          >
            <SlidersHorizontal size={14} />
            <span>Advanced</span>
            {showAdvanced ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => {
              setSessionId(createSessionId());
              setLatestSnapshot(null);
              addToast("Started a fresh assistant session.", "info");
            }}
            disabled={sending}
          >
            <RotateCcw size={14} />
            <span>New Session</span>
          </button>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleClearHistory}
            disabled={clearing || sending || history.length === 0}
          >
            <Trash2 size={14} />
            <span>{clearing ? "Clearing..." : "Clear"}</span>
          </button>
        </div>
      </div>

      {showAdvanced && (
        <div
          className="card"
          style={{
            padding: "0.75rem 1rem",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: "0.75rem",
          }}
        >
          <span style={{ fontSize: "0.85rem", fontWeight: 500, color: "#334155" }}>
            Document Search Mode
          </span>
          <select
            className="select"
            aria-label="Document search mode"
            style={{ width: "220px" }}
            value={retrievalMode}
            onChange={(e) => setRetrievalMode(e.target.value)}
          >
            <option value="hybrid">Balanced Search (Default)</option>
            <option value="semantic">Semantic Meaning</option>
            <option value="bm25">Exact Keyword Match</option>
          </select>
        </div>
      )}

      {latestSnapshot && (
        <div className="kpi-grid" style={{ marginBottom: 0 }}>
          <div className="kpi-card">
            <div className="kpi-top">
              <span>Live Project Progress</span>
              <span className="badge badge-green">Live Data</span>
            </div>
            <div className="kpi-value" style={{ fontSize: "1.1rem" }}>
              {latestSnapshot.dashboard.completed_tasks}/{latestSnapshot.dashboard.total_tasks} tasks done
            </div>
            <div className="kpi-sub">
              {latestSnapshot.dashboard.overdue_tasks} overdue · {latestSnapshot.dashboard.avg_progress}% avg progress
            </div>
          </div>
          {latestSnapshot.ml && (
            <div className="kpi-card">
              <div className="kpi-top">
                <span>Effort-Overrun Risk</span>
                <span className="badge badge-blue">Advisory</span>
              </div>
              <div className="kpi-value" style={{ fontSize: "1.1rem" }}>
                {latestSnapshot.ml.project_risk_level} ({(latestSnapshot.ml.project_risk_score * 100).toFixed(1)}%)
              </div>
              <div className="kpi-sub">
                {latestSnapshot.ml.critical_risk_tasks} Critical · {latestSnapshot.ml.high_risk_tasks} High Risk open tasks
              </div>
            </div>
          )}
        </div>
      )}

      <div className="card">
        <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap", marginBottom: "1rem" }}>
          {QUICK_PROMPTS.map((q) => (
            <button
              key={q}
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => sendMessage(q)}
              disabled={sending}
            >
              <Sparkles size={13} color="#2563eb" />
              <span>{q}</span>
            </button>
          ))}
        </div>

        <div
          style={{
            minHeight: "260px",
            maxHeight: "480px",
            overflowY: "auto",
            display: "grid",
            gap: "0.9rem",
            padding: "0.25rem 0",
            marginBottom: "1rem",
          }}
        >
          {loading ? (
            <div className="loading-box">
              <Loader2 size={20} className="spin" />
              <span>Loading conversation...</span>
            </div>
          ) : history.length === 0 ? (
            <div style={{ color: "#64748b", textAlign: "center", padding: "2rem 1rem" }}>
              Ask a question below about your project progress, tasks, risks, recommendations, or uploaded PDFs.
            </div>
          ) : (
            history.map((turn) => (
              <div key={turn.id} style={{ display: "grid", gap: "0.45rem" }}>
                <div
                  style={{
                    justifySelf: "end",
                    background: "#2563eb",
                    color: "#ffffff",
                    padding: "0.65rem 0.9rem",
                    borderRadius: "10px",
                    maxWidth: "82%",
                    fontSize: "0.9rem",
                  }}
                >
                  {turn.message}
                </div>
                <div
                  style={{
                    justifySelf: "start",
                    background: "#f8fafc",
                    border: "1px solid #e2e8f0",
                    padding: "0.85rem 1rem",
                    borderRadius: "10px",
                    maxWidth: "94%",
                    fontSize: "0.9rem",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.45rem", gap: "0.5rem" }}>
                    <strong style={{ fontSize: "0.8rem", color: "#2563eb" }}>AI Assistant</strong>
                    {turn.answer_mode !== "gemini" && (
                      <span className="badge badge-slate">Document Summary</span>
                    )}
                  </div>
                  <MarkdownContent content={turn.answer} sanitize />

                  {turn.shap_highlights && turn.shap_highlights.length > 0 && (
                    <div style={{ marginTop: "0.65rem", paddingTop: "0.55rem", borderTop: "1px solid #e2e8f0" }}>
                      <div style={{ fontSize: "0.78rem", fontWeight: 600, color: "#475569", marginBottom: "0.25rem" }}>
                        Key Risk Drivers (Live Project Tasks)
                      </div>
                      {turn.shap_highlights.map((sh) => (
                        <div key={sh.task_title} style={{ fontSize: "0.8rem", color: "#334155" }}>
                          • <strong>{sh.task_title}</strong> ({(sh.effort_overrun_probability * 100).toFixed(1)}% {sh.risk_level}):{" "}
                          {sh.top_drivers.map((d) => sanitizeUserFacingText(d)).join(", ")}
                        </div>
                      ))}
                    </div>
                  )}

                  {turn.recommendations && turn.recommendations.length > 0 && (
                    <div style={{ marginTop: "0.55rem", paddingTop: "0.5rem", borderTop: "1px solid #e2e8f0" }}>
                      <div style={{ fontSize: "0.78rem", fontWeight: 600, color: "#b45309", marginBottom: "0.25rem", display: "flex", alignItems: "center", gap: "0.3rem" }}>
                        <Lightbulb size={13} />
                        Recommended Actions
                      </div>
                      {turn.recommendations.map((rec, idx) => (
                        <div key={`${rec.title}-${idx}`} style={{ fontSize: "0.8rem", color: "#334155" }}>
                          • <strong>{sanitizeUserFacingText(rec.title)}:</strong>{" "}
                          {cleanRecommendationRationale(rec.action)}
                        </div>
                      ))}
                    </div>
                  )}

                  <ExpandableSources
                    sources={turn.citations}
                    title="Sources"
                    subtitle="Uploaded baseline documents"
                    compact
                  />
                </div>
              </div>
            ))
          )}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendMessage();
          }}
          style={{ display: "flex", gap: "0.6rem" }}
        >
          <input
            className="input"
            placeholder="Ask about project progress, tasks, risks, or documents..."
            value={message}
            onChange={(e) => setMessage(e.target.value)}
            required
          />
          <button type="submit" className="btn btn-primary" disabled={sending}>
            {sending ? <Loader2 size={15} className="spin" /> : <Send size={15} />}
            <span>{sending ? "Thinking..." : "Send"}</span>
          </button>
        </form>
      </div>
    </div>
  );
}
