import { useCallback, useEffect, useState } from "react";
import { AlertCircle, ChevronDown, ChevronUp, RefreshCw, ShieldCheck, Sparkles } from "lucide-react";
import { chatApi, healthApi } from "../api/client.js";
import { useAuth } from "../context/AuthContext.jsx";
import { useToast } from "../context/ToastContext.jsx";

export function SettingsPage() {
  const { user } = useAuth();
  const { addToast } = useToast();
  const [systemOpen, setSystemOpen] = useState(false);
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [checking, setChecking] = useState(true);
  const [verifyingGemini, setVerifyingGemini] = useState(false);
  const [geminiVerifyResult, setGeminiVerifyResult] = useState(null);

  const checkHealth = useCallback(async () => {
    setChecking(true);
    setHealthError("");
    try {
      const data = await healthApi.check();
      setHealth(data);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to fetch system health status.";
      setHealthError(msg);
      addToast(msg, "error");
    } finally {
      setChecking(false);
    }
  }, [addToast]);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  const handleVerifyGemini = async () => {
    setVerifyingGemini(true);
    try {
      const res = await chatApi.verifyGemini();
      setGeminiVerifyResult(res);
      addToast(res.detail, res.verified ? "success" : "info");
    } catch (err) {
      addToast(err instanceof Error ? err.message : "Gemini check failed.", "error");
    } finally {
      setVerifyingGemini(false);
    }
  };

  const mongo = health?.checks?.mongodb;
  const gemini = health?.checks?.gemini;

  return (
    <div style={{ display: "grid", gap: "1rem", maxWidth: "820px" }}>
      <div className="card">
        <div className="card-header">
          <h3 className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <ShieldCheck size={18} color="#2563eb" />
            Authenticated Account
          </h3>
        </div>
        <div className="form-grid">
          <div>
            <div style={{ fontSize: "0.78rem", color: "#64748b" }}>Full Name</div>
            <div style={{ fontWeight: 600 }}>{user?.full_name}</div>
          </div>
          <div>
            <div style={{ fontSize: "0.78rem", color: "#64748b" }}>Email</div>
            <div style={{ fontWeight: 600 }}>{user?.email}</div>
          </div>
          <div>
            <div style={{ fontSize: "0.78rem", color: "#64748b" }}>Role</div>
            <div style={{ fontWeight: 600, textTransform: "capitalize" }}>{user?.role}</div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header" style={{ marginBottom: systemOpen ? "0.9rem" : 0 }}>
          <div>
            <h3 className="card-title">System Status</h3>
            <span style={{ fontSize: "0.82rem", color: "#64748b" }}>
              Backend services, database connection, and AI availability
            </span>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            aria-expanded={systemOpen}
            onClick={() => setSystemOpen((prev) => !prev)}
          >
            <span>{systemOpen ? "Hide System Status" : "Show System Status"}</span>
            {systemOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
        </div>

        {systemOpen && (
          <>
            <div style={{ display: "flex", gap: "0.5rem", justifyContent: "flex-end", marginBottom: "0.85rem" }}>
              <button type="button" className="btn btn-secondary btn-sm" onClick={handleVerifyGemini} disabled={verifyingGemini}>
                <Sparkles size={14} />
                <span>{verifyingGemini ? "Verifying Gemini..." : "Verify Gemini API"}</span>
              </button>
              <button type="button" className="btn btn-secondary btn-sm" onClick={checkHealth} disabled={checking}>
                <RefreshCw size={14} className={checking ? "spin" : ""} />
                <span>Re-check</span>
              </button>
            </div>

            {healthError && (
              <div className="alert alert-error" role="alert">
                <AlertCircle size={17} />
                <span>{healthError}</span>
              </div>
            )}

            <div className="kpi-grid" style={{ marginBottom: geminiVerifyResult ? "1rem" : 0 }}>
              <div className="kpi-card">
                <div className="kpi-top">FastAPI Backend</div>
                <div className="kpi-value" style={{ fontSize: "1.15rem", color: "#15803d" }}>
                  {health?.status?.toUpperCase() || "—"} (v{health?.version || "—"})
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-top">MongoDB Atlas</div>
                <div
                  className="kpi-value"
                  style={{ fontSize: "1.15rem", color: mongo?.connected ? "#15803d" : "#b45309" }}
                >
                  {mongo?.connected ? "Connected" : "Disconnected"}
                </div>
                <div className="kpi-sub">{mongo?.detail}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-top">Gemini API Key</div>
                <div
                  className="kpi-value"
                  style={{ fontSize: "1.15rem", color: gemini?.configured ? "#15803d" : "#b45309" }}
                >
                  {gemini?.configured ? "Configured" : "Not Configured"}
                </div>
                <div className="kpi-sub">
                  {gemini?.configured ? "Generative synthesis active" : "Add GEMINI_API_KEY to .env"}
                </div>
              </div>
            </div>

            {geminiVerifyResult && (
              <div className={`alert ${geminiVerifyResult.verified ? "alert-info" : "alert-error"}`} style={{ marginBottom: 0 }}>
                <span>{geminiVerifyResult.detail}</span>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
