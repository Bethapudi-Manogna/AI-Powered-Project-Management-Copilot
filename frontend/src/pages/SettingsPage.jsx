import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  LogOut,
  RefreshCw,
  Save,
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

function PasswordInputField({
  id,
  label,
  value,
  onChange,
  visible,
  onToggleVisible,
  autoComplete,
  minLength,
}) {
  return (
    <div className="field" style={{ marginBottom: 0 }}>
      <label htmlFor={id}>{label}</label>
      <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
        <input
          id={id}
          className="input"
          style={{ paddingRight: "2.4rem" }}
          type={visible ? "text" : "password"}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          autoComplete={autoComplete}
          minLength={minLength}
          required
        />
        <button
          type="button"
          onClick={onToggleVisible}
          aria-label={`${visible ? "Hide" : "Show"} ${label.toLowerCase()}`}
          style={{
            position: "absolute",
            right: "0.45rem",
            background: "transparent",
            border: "none",
            padding: "0.25rem",
            cursor: "pointer",
            color: "#64748b",
            display: "inline-flex",
            alignItems: "center",
          }}
        >
          {visible ? <EyeOff size={16} /> : <Eye size={16} />}
        </button>
      </div>
    </div>
  );
}

export function SettingsPage() {
  const { user, logout, updateProfile, changePassword } = useAuth();
  const { addToast } = useToast();

  // Profile edit state
  const [fullName, setFullName] = useState(user?.full_name || "");
  const [savingProfile, setSavingProfile] = useState(false);
  const [profileFeedback, setProfileFeedback] = useState({ type: "", text: "" });

  // Password change state
  const [passwordForm, setPasswordForm] = useState({
    currentPassword: "",
    newPassword: "",
    confirmPassword: "",
  });
  const [showPasswords, setShowPasswords] = useState({
    current: false,
    next: false,
    confirm: false,
  });
  const [changingPassword, setChangingPassword] = useState(false);
  const [passwordFeedback, setPasswordFeedback] = useState({ type: "", text: "" });

  // Browser preferences
  const [prefs, setPrefs] = useState(() => getPreferences());

  // Availability & collapsed diagnostics
  const [systemOpen, setSystemOpen] = useState(false);
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [checking, setChecking] = useState(true);
  const [verifyingGemini, setVerifyingGemini] = useState(false);
  const [geminiVerifyResult, setGeminiVerifyResult] = useState(null);
  const [geminiStatusInfo, setGeminiStatusInfo] = useState(null);
  const [signingOut, setSigningOut] = useState(false);

  useEffect(() => {
    setFullName(user?.full_name || "");
  }, [user?.full_name]);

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

  const handleSaveProfile = async (e) => {
    e.preventDefault();
    const cleaned = fullName.trim();
    if (cleaned.length < 2) {
      setProfileFeedback({
        type: "error",
        text: "Full name must be at least 2 characters.",
      });
      return;
    }
    setSavingProfile(true);
    setProfileFeedback({ type: "", text: "" });
    try {
      const updated = await updateProfile(cleaned);
      setFullName(updated.full_name);
      setProfileFeedback({ type: "success", text: "Profile name saved." });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to update profile.";
      setProfileFeedback({ type: "error", text: msg });
      addToast(msg, "error");
    } finally {
      setSavingProfile(false);
    }
  };

  const handleChangePassword = async (e) => {
    e.preventDefault();
    const { currentPassword, newPassword, confirmPassword } = passwordForm;
    setPasswordFeedback({ type: "", text: "" });

    if (newPassword.length < 8) {
      setPasswordFeedback({
        type: "error",
        text: "New password must be at least 8 characters long.",
      });
      return;
    }
    if (newPassword !== confirmPassword) {
      setPasswordFeedback({
        type: "error",
        text: "New password and confirmation do not match.",
      });
      return;
    }
    if (newPassword === currentPassword) {
      setPasswordFeedback({
        type: "error",
        text: "New password must differ from your current password.",
      });
      return;
    }

    setChangingPassword(true);
    try {
      const res = await changePassword(currentPassword, newPassword);
      setPasswordForm({ currentPassword: "", newPassword: "", confirmPassword: "" });
      setPasswordFeedback({
        type: "success",
        text: res?.message || "Password updated and active session refreshed.",
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Password change failed.";
      setPasswordFeedback({ type: "error", text: msg });
      addToast(msg, "error");
    } finally {
      setChangingPassword(false);
    }
  };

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
  const profileUnchanged = fullName.trim() === (user?.full_name || "").trim();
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
            Manage your profile, password security, preferences, and workspace service availability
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
        </div>

        <form onSubmit={handleSaveProfile} style={{ display: "grid", gap: "0.9rem" }}>
          <div className="form-grid" style={{ alignItems: "end" }}>
            <div className="field" style={{ marginBottom: 0 }}>
              <label htmlFor="profile-full-name">Full Name</label>
              <input
                id="profile-full-name"
                className="input"
                type="text"
                minLength={2}
                maxLength={100}
                required
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
              />
            </div>

            <div>
              <div style={{ fontSize: "0.78rem", color: "#64748b", marginBottom: "0.2rem" }}>
                Email Address
              </div>
              <div style={{ fontWeight: 600 }}>{user?.email || "—"}</div>
            </div>

            <div>
              <div style={{ fontSize: "0.78rem", color: "#64748b", marginBottom: "0.2rem" }}>
                Account Role
              </div>
              <div style={{ fontWeight: 600, textTransform: "capitalize" }}>
                {user?.role || "—"}
              </div>
            </div>

            <div>
              <div style={{ fontSize: "0.78rem", color: "#64748b", marginBottom: "0.2rem" }}>
                Member Since
              </div>
              <div style={{ fontWeight: 600 }}>{formattedCreatedAt}</div>
            </div>
          </div>

          {profileFeedback.text && (
            <div
              className={`alert ${profileFeedback.type === "error" ? "alert-error" : "alert-info"}`}
              role={profileFeedback.type === "error" ? "alert" : "status"}
              style={{ marginBottom: 0 }}
            >
              {profileFeedback.type === "error" ? <AlertCircle size={17} /> : <CheckCircle2 size={17} />}
              <span>{profileFeedback.text}</span>
            </div>
          )}

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
            <span style={{ fontSize: "0.8rem", color: "#64748b" }}>
              Email address and workspace authorization role are managed by your account record.
            </span>
            <button
              type="submit"
              className="btn btn-primary btn-sm"
              disabled={savingProfile || profileUnchanged}
            >
              {savingProfile ? <Loader2 size={14} className="spin" /> : <Save size={14} />}
              <span>{savingProfile ? "Saving..." : "Save Profile"}</span>
            </button>
          </div>
        </form>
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

        <form onSubmit={handleChangePassword} style={{ display: "grid", gap: "0.9rem" }}>
          <div className="form-grid">
            <PasswordInputField
              id="sec-current-password"
              label="Current Password"
              value={passwordForm.currentPassword}
              onChange={(val) => setPasswordForm((p) => ({ ...p, currentPassword: val }))}
              visible={showPasswords.current}
              onToggleVisible={() => setShowPasswords((p) => ({ ...p, current: !p.current }))}
              autoComplete="current-password"
              minLength={1}
            />
            <PasswordInputField
              id="sec-new-password"
              label="New Password"
              value={passwordForm.newPassword}
              onChange={(val) => setPasswordForm((p) => ({ ...p, newPassword: val }))}
              visible={showPasswords.next}
              onToggleVisible={() => setShowPasswords((p) => ({ ...p, next: !p.next }))}
              autoComplete="new-password"
              minLength={8}
            />
            <PasswordInputField
              id="sec-confirm-password"
              label="Confirm New Password"
              value={passwordForm.confirmPassword}
              onChange={(val) => setPasswordForm((p) => ({ ...p, confirmPassword: val }))}
              visible={showPasswords.confirm}
              onToggleVisible={() => setShowPasswords((p) => ({ ...p, confirm: !p.confirm }))}
              autoComplete="new-password"
              minLength={8}
            />
          </div>

          {passwordFeedback.text && (
            <div
              className={`alert ${passwordFeedback.type === "error" ? "alert-error" : "alert-info"}`}
              role={passwordFeedback.type === "error" ? "alert" : "status"}
              style={{ marginBottom: 0 }}
            >
              {passwordFeedback.type === "error" ? <AlertCircle size={17} /> : <CheckCircle2 size={17} />}
              <span>{passwordFeedback.text}</span>
            </div>
          )}

          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              gap: "0.75rem",
              flexWrap: "wrap",
              paddingTop: "0.25rem",
              borderTop: "1px solid #e2e8f0",
            }}
          >
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleSignOut}
              disabled={signingOut}
            >
              <LogOut size={14} />
              <span>{signingOut ? "Signing out..." : "Sign Out"}</span>
            </button>

            <button
              type="submit"
              className="btn btn-primary btn-sm"
              disabled={
                changingPassword ||
                !passwordForm.currentPassword ||
                !passwordForm.newPassword ||
                !passwordForm.confirmPassword
              }
            >
              {changingPassword ? <Loader2 size={14} className="spin" /> : <Lock size={14} />}
              <span>{changingPassword ? "Updating Password..." : "Update Password"}</span>
            </button>
          </div>
        </form>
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
