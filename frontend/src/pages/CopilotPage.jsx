import { useCallback, useEffect, useState } from "react";
import { Bot, Info, Lightbulb, Loader2, RotateCcw, Send, Sparkles, Trash2 } from "lucide-react";
import { chatApi, projectsApi } from "../api/client.js";
import { useToast } from "../context/ToastContext.jsx";

function createSessionId() {
  return Math.random().toString(36).slice(2, 14);
}

const QUICK_PROMPTS = [
  "Summarize current project progress, overdue tasks, and ML SHAP risk drivers.",
  "What mitigation steps or constraints are mentioned in the uploaded PDFs?",
  "Which tasks should be prioritized first based on deadlines and effort risk?",
];

export function CopilotPage() {
  const { addToast } = useToast();
  const [projects, setProjects] = useState([]);
  const [projectId, setProjectId] = useState("");
  const [retrievalMode, setRetrievalMode] = useState("hybrid");
  const [sessionId, setSessionId] = useState(() => createSessionId());
  const [geminiStatus, setGeminiStatus] = useState(null);
  const [history, setHistory] = useState([]);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(true);
  const [sending, setSending] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [latestSnapshot, setLatestSnapshot] = useState(null);

  const loadInitial = useCallback(async () => {
    setLoading(true);
    try {
      const [projList, hist, gemStat] = await Promise.all([
        projectsApi.list(),
        chatApi.history(projectId),
        chatApi.geminiStatus().catch(() => null),
      ]);
      setProjects(projList);
      setHistory(hist);
      setGeminiStatus(gemStat);
    } catch (err) {
      addToast(err instanceof Error ? err.message : "Failed to load Copilot history.", "error");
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
            AI Project Copilot (Dashboard + PDFs + ML + SHAP)
          </h3>
          <span style={{ fontSize: "0.84rem", color: "#64748b" }}>
            Grounded answers combining project metrics, ML effort-overrun predictions, SHAP drivers, and PDF citations
          </span>
        </div>

        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap", alignItems: "center" }}>
          {geminiStatus && (
            <span className={`badge ${geminiStatus.configured ? "badge-green" : "badge-amber"}`}>
              {geminiStatus.configured
                ? `Gemini (${geminiStatus.model}) Ready`
                : "Extractive Mode (GEMINI_API_KEY Unset)"}
            </span>
          )}

          <select
            className="select"
            aria-label="Copilot project context"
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

          <select
            className="select"
            aria-label="Copilot retrieval mode"
            style={{ width: "170px" }}
            value={retrievalMode}
            onChange={(e) => setRetrievalMode(e.target.value)}
          >
            <option value="hybrid">Hybrid RRF</option>
            <option value="semantic">Semantic Only</option>
            <option value="bm25">BM25 Only</option>
          </select>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => {
              setSessionId(createSessionId());
              setLatestSnapshot(null);
              addToast("Started a fresh Copilot session context.", "info");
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

      <div className="alert alert-info" style={{ marginBottom: 0 }}>
        <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
        <span>
          ML probabilities predict advisory <strong>effort-overrun</strong> risk (distinct from calendar deadlines) and are paired with SHAP attributions and uploaded PDF evidence.
        </span>
      </div>

      {latestSnapshot && (
        <div className="kpi-grid" style={{ marginBottom: 0 }}>
          <div className="kpi-card">
            <div className="kpi-top">Dashboard Context</div>
            <div className="kpi-value" style={{ fontSize: "1.1rem" }}>
              {latestSnapshot.dashboard.completed_tasks}/{latestSnapshot.dashboard.total_tasks} tasks done
            </div>
            <div className="kpi-sub">
              {latestSnapshot.dashboard.overdue_tasks} overdue · {latestSnapshot.dashboard.avg_progress}% avg progress
            </div>
          </div>
          {latestSnapshot.ml && (
            <div className="kpi-card">
              <div className="kpi-top">ML Risk &amp; SHAP Context</div>
              <div className="kpi-value" style={{ fontSize: "1.1rem" }}>
                {latestSnapshot.ml.project_risk_level} ({(latestSnapshot.ml.project_risk_score * 100).toFixed(1)}%)
              </div>
              <div className="kpi-sub">
                {latestSnapshot.ml.critical_risk_tasks} Critical · {latestSnapshot.ml.high_risk_tasks} High ({latestSnapshot.ml.model_name})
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
              Ask a question below to query your project dashboard, ML/SHAP predictions, corrective recommendations, and uploaded PDFs.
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
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.35rem", gap: "0.5rem" }}>
                    <strong style={{ fontSize: "0.8rem", color: "#2563eb" }}>PM Copilot</strong>
                    <span className="badge badge-slate">
                      {turn.answer_mode === "gemini" ? "Gemini" : "Extractive Evidence"}
                    </span>
                  </div>
                  <div style={{ whiteSpace: "pre-line", color: "#0f172a" }}>{turn.answer}</div>

                  {turn.shap_highlights && turn.shap_highlights.length > 0 && (
                    <div style={{ marginTop: "0.6rem", paddingTop: "0.5rem", borderTop: "1px solid #e2e8f0" }}>
                      <div style={{ fontSize: "0.78rem", fontWeight: 600, color: "#475569", marginBottom: "0.25rem" }}>
                        SHAP Risk Drivers
                      </div>
                      {turn.shap_highlights.map((sh) => (
                        <div key={sh.task_title} style={{ fontSize: "0.8rem", color: "#334155" }}>
                          • <strong>{sh.task_title}</strong> ({(sh.effort_overrun_probability * 100).toFixed(1)}% {sh.risk_level}):{" "}
                          {sh.top_drivers.join(", ")}
                        </div>
                      ))}
                    </div>
                  )}

                  {turn.recommendations && turn.recommendations.length > 0 && (
                    <div style={{ marginTop: "0.55rem", paddingTop: "0.5rem", borderTop: "1px solid #e2e8f0" }}>
                      <div style={{ fontSize: "0.78rem", fontWeight: 600, color: "#b45309", marginBottom: "0.25rem", display: "flex", alignItems: "center", gap: "0.3rem" }}>
                        <Lightbulb size={13} />
                        Corrective Recommendations
                      </div>
                      {turn.recommendations.map((rec, idx) => (
                        <div key={`${rec.title}-${idx}`} style={{ fontSize: "0.8rem", color: "#334155" }}>
                          • <strong>{rec.title}:</strong> {rec.action}
                        </div>
                      ))}
                    </div>
                  )}

                  {turn.citations && turn.citations.length > 0 && (
                    <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap", marginTop: "0.6rem" }}>
                      {turn.citations.map((cit) => (
                        <span key={cit.chunk_id} className="badge badge-blue">
                          {cit.citation_label}
                        </span>
                      ))}
                    </div>
                  )}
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
            placeholder="Ask Copilot about tasks, risks, SHAP drivers, or PDF documents..."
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
