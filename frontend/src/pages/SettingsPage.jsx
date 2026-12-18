import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Lock,
  LogOut,
  RefreshCw,
  Settings as SettingsIcon,
  Sliders,
  Sparkles,
  User,
} from "lucide-react";
import { chatApi, healthApi } from "../api/client.js";
import { useAuth } from "../context/AuthContext.jsx";
import { useToast } from "../context/ToastContext.jsx";
import {
  getPreferences,
  resetPreferences,
  savePreferences,
  VALID_DEFAULT_ROUTES,
} from "../utils/preferences.js";

export function SettingsPage() {
  const { user, logout } = useAuth();
  const { addToast } = useToast();
  const [prefs, setPrefs] = useState(() => getPreferences());
  const [systemOpen, setSystemOpen] = useState(false);
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [checking, setChecking] = useState(true);
  const [verifyingGemini, setVerifyingGemini] = useState(false);
  const [geminiVerifyResult, setGeminiVerifyResult] = useState(null);
  const [geminiStatusInfo, setGeminiStatusInfo] = useState(null);
  const [signingOut, setSigningOut] = useState(false);

  const checkHealth = useCallback(async () => {
    setChecking(true);
    setHealthError("");
    try {
      const data = await healthApi.check();
      setHealth(data);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to fetch service availability.";
      setHealth(null);
      setHealthError(msg);
      addToast(msg, "error");
    } finally {
      setChecking(false);
    }
  }, [addToast]);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    if (!systemOpen || geminiStatusInfo) return;
    chatApi.geminiStatus().then(setGeminiStatusInfo).catch(() => null);
  }, [systemOpen, geminiStatusInfo]);

  const handleVerifyGemini = async () => {
    setVerifyingGemini(true);
    try {
      const res = await chatApi.verifyGemini();
      setGeminiVerifyResult(res);
      addToast(res.detail, res.verified ? "success" : "info");
    } catch (err) {
      addToast(err instanceof Error ? err.message : "AI verification check failed.", "error");
    } finally {
      setVerifyingGemini(false);
    }
  };

  const handlePreferenceChange = (patch) => {
    const updated = savePreferences({ ...prefs, ...patch });
    setPrefs(updated);
    addToast("Display preferences updated.", "success");
  };

  const handleResetPrefs = () => {
    const restored = resetPreferences();
    setPrefs(restored);
    addToast("Preferences restored to defaults.", "info");
  };

  const handleSignOut = async () => {
    setSigningOut(true);
    try {
      await logout();
    } finally {
      setSigningOut(false);
    }
  };

  const mongo = health?.checks?.mongodb;
  const gemini = health?.checks?.gemini;
  const appUp = Boolean(!healthError && health?.status === "ok" && health?.checks?.api !== "down");
  const formattedCreatedAt = user?.created_at
    ? new Date(user.created_at).toLocaleDateString(undefined, {
        year: "numeric",
        month: "short",
        day: "numeric",
      })
    : "—";

  return (
    <div style={{ display: "grid", gap: "1rem", maxWidth: "860px" }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <div>
          <h3 className="card-title" style={{ fontSize: "1.18rem", display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <SettingsIcon size={20} color="#2563eb" />
            Settings
          </h3>
          <span style={{ fontSize: "0.84rem", color: "#64748b" }}>
            Manage your profile, security, display preferences, and workspace service availability
          </span>
        </div>
      </div>

      {/* 1. My Profile */}
      <section className="card" aria-labelledby="settings-profile-heading">
        <div className="card-header">
          <h4 id="settings-profile-heading" className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <User size={18} color="#2563eb" />
            My Profile
          </h4>
          <span className="badge badge-slate">Read-only</span>
        </div>
        <div className="form-grid">
          <div>
            <div style={{ fontSize: "0.78rem", color: "#64748b" }}>Full Name</div>
            <div style={{ fontWeight: 600 }}>{user?.full_name || "—"}</div>
          </div>
          <div>
            <div style={{ fontSize: "0.78rem", color: "#64748b" }}>Email Address</div>
            <div style={{ fontWeight: 600 }}>{user?.email || "—"}</div>
          </div>
          <div>
            <div style={{ fontSize: "0.78rem", color: "#64748b" }}>Account Role</div>
            <div style={{ fontWeight: 600, textTransform: "capitalize" }}>{user?.role || "—"}</div>
          </div>
          <div>
            <div style={{ fontSize: "0.78rem", color: "#64748b" }}>Member Since</div>
            <div style={{ fontWeight: 600 }}>{formattedCreatedAt}</div>
          </div>
        </div>
        <p style={{ margin: "0.85rem 0 0", fontSize: "0.8rem", color: "#64748b" }}>
          Profile attributes are managed by your account record; self-service profile editing is not currently enabled by the backend API.
        </p>
      </section>

      {/* 2. Account & Security */}
      <section className="card" aria-labelledby="settings-security-heading">
        <div className="card-header">
          <h4 id="settings-security-heading" className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <Lock size={18} color="#2563eb" />
            Account &amp; Security
          </h4>
          <span className="badge badge-green">Active Session</span>
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "1rem", flexWrap: "wrap" }}>
          <div style={{ display: "grid", gap: "0.25rem" }}>
            <div style={{ fontSize: "0.9rem", fontWeight: 500 }}>
              Signed in with bearer token authentication
            </div>
            <div style={{ fontSize: "0.8rem", color: "#64748b" }}>
              Signing out revokes your active session token on this device. Password changes require a dedicated backend endpoint.
            </div>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleSignOut}
            disabled={signingOut}
          >
            <LogOut size={14} />
            <span>{signingOut ? "Signing out..." : "Sign Out"}</span>
          </button>
        </div>
      </section>

      {/* 3. Preferences */}
      <section className="card" aria-labelledby="settings-preferences-heading">
        <div className="card-header">
          <div>
            <h4 id="settings-preferences-heading" className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
              <Sliders size={18} color="#2563eb" />
              Preferences
            </h4>
            <span style={{ fontSize: "0.8rem", color: "#64748b" }}>
              Display preferences saved locally in this browser
            </span>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={handleResetPrefs}>
            Reset Defaults
          </button>
        </div>

        <div className="form-grid" style={{ alignItems: "center" }}>
          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="pref-default-route">Default Start Page</label>
            <select
              id="pref-default-route"
              className="select"
              value={prefs.defaultRoute}
              onChange={(e) => handlePreferenceChange({ defaultRoute: e.target.value })}
            >
              {VALID_DEFAULT_ROUTES.map((route) => (
                <option key={route.value} value={route.value}>
                  {route.label}
                </option>
              ))}
            </select>
          </div>

          <label style={{ display: "flex", alignItems: "center", gap: "0.55rem", fontSize: "0.88rem", fontWeight: 500, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={prefs.compactTables}
              onChange={(e) => handlePreferenceChange({ compactTables: e.target.checked })}
            />
            <span>Use compact table row spacing</span>
          </label>
        </div>
      </section>

      {/* 4. Service Availability */}
      <section className="card" aria-labelledby="settings-availability-heading">
        <div className="card-header">
          <div>
            <h4 id="settings-availability-heading" className="card-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
              <Activity size={18} color="#2563eb" />
              Service Availability
            </h4>
            <span style={{ fontSize: "0.8rem", color: "#64748b" }}>
              Live operational status of workspace capabilities
            </span>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={checkHealth} disabled={checking}>
            <RefreshCw size={14} className={checking ? "spin" : ""} />
            <span>{checking ? "Checking..." : "Refresh Status"}</span>
          </button>
        </div>

        {healthError && (
          <div className="alert alert-error" role="alert">
            <AlertCircle size={17} />
            <span>{healthError}</span>
          </div>
        )}

        <div className="kpi-grid" style={{ marginBottom: 0 }}>
          <div className="kpi-card">
            <div className="kpi-top">Application Service</div>
            <div
              className="kpi-value"
              style={{ fontSize: "1.12rem", color: checking && !health ? "#64748b" : appUp ? "#15803d" : "#b91c1c" }}
            >
              {checking && !health ? "Checking..." : appUp ? "Operational" : "Unavailable"}
            </div>
            <div className="kpi-sub">
              {appUp ? "Core workspace requests active" : "Unable to reach application service"}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">Workspace Storage</div>
            <div
              className="kpi-value"
              style={{
                fontSize: "1.12rem",
                color: checking && !health ? "#64748b" : healthError ? "#b91c1c" : mongo?.connected ? "#15803d" : "#b45309",
              }}
            >
              {checking && !health
                ? "Checking..."
                : healthError
                ? "Unknown"
                : mongo?.connected
                ? "Available"
                : "Unavailable"}
            </div>
            <div className="kpi-sub">
              {mongo?.connected
                ? "Projects, tasks, and files reachable"
                : "Database connectivity issue detected"}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">AI Assistant Features</div>
            <div
              className="kpi-value"
              style={{
                fontSize: "1.12rem",
                color: checking && !health ? "#64748b" : healthError ? "#b91c1c" : gemini?.configured ? "#15803d" : "#b45309",
              }}
            >
              {checking && !health
                ? "Checking..."
                : healthError
                ? "Unknown"
                : gemini?.configured
                ? "Available"
                : "Limited Mode"}
            </div>
            <div className="kpi-sub">
              {gemini?.configured
                ? "Full assistant synthesis active"
                : "Document excerpt fallback active"}
            </div>
          </div>
        </div>
      </section>

      {/* 5. Advanced System Information */}
      <section className="card" aria-labelledby="settings-advanced-heading">
        <div className="card-header" style={{ marginBottom: systemOpen ? "0.9rem" : 0 }}>
          <div>
            <h4 id="settings-advanced-heading" className="card-title">
              Advanced System Information
            </h4>
            <span style={{ fontSize: "0.82rem", color: "#64748b" }}>
              Technical runtime diagnostics, versions, and live connectivity checks
            </span>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            aria-expanded={systemOpen}
            onClick={() => setSystemOpen((prev) => !prev)}
          >
            <span>
              {systemOpen ? "Hide Advanced System Information" : "Show Advanced System Information"}
            </span>
            {systemOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
        </div>

        {systemOpen && (
          <>
            <div style={{ display: "flex", gap: "0.5rem", justifyContent: "flex-end", marginBottom: "0.85rem", flexWrap: "wrap" }}>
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
              <div className="alert alert-error">
                <AlertCircle size={17} />
                <span>{healthError}</span>
              </div>
            )}

            <div className="kpi-grid" style={{ marginBottom: geminiVerifyResult ? "1rem" : 0 }}>
              <div className="kpi-card">
                <div className="kpi-top">FastAPI Backend</div>
                <div className="kpi-value" style={{ fontSize: "1.1rem", color: appUp ? "#15803d" : "#b91c1c" }}>
                  {health?.status?.toUpperCase() || "—"} (v{health?.version || "—"})
                </div>
                <div className="kpi-sub">Environment: {health?.environment || "—"}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-top">MongoDB Atlas</div>
                <div
                  className="kpi-value"
                  style={{ fontSize: "1.1rem", color: mongo?.connected ? "#15803d" : "#b45309" }}
                >
                  {mongo?.connected ? "Connected" : "Disconnected"}
                </div>
                <div className="kpi-sub">{mongo?.detail || "No database telemetry"}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-top">Gemini API Key</div>
                <div
                  className="kpi-value"
                  style={{ fontSize: "1.1rem", color: gemini?.configured ? "#15803d" : "#b45309" }}
                >
                  {gemini?.configured ? "Configured" : "Not Configured"}
                </div>
                <div className="kpi-sub">
                  {geminiStatusInfo?.model
                    ? `Model: ${geminiStatusInfo.model}`
                    : gemini?.configured
                    ? "Generative synthesis active"
                    : "Add GEMINI_API_KEY to .env"}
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
      </section>
    </div>
  );
}
