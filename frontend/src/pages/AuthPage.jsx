import { useState } from "react";
import { AlertCircle, Loader2, Sparkles } from "lucide-react";
import { useAuth } from "../context/AuthContext.jsx";

export function AuthPage() {
  const { login, register } = useAuth();
  const [mode, setMode] = useState("login");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      if (mode === "login") {
        await login({ email, password });
      } else {
        await register({ full_name: fullName, email, password });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="auth-page">
      <div className="auth-card">
        <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", marginBottom: "0.4rem" }}>
          <Sparkles size={22} color="#2563eb" />
          <h1 style={{ margin: 0, fontSize: "1.28rem" }}>AI-Powered PM Copilot</h1>
        </div>
        <p style={{ margin: "0 0 1.25rem", color: "#64748b", fontSize: "0.88rem" }}>
          Sign in to manage your research projects, tasks, and CSV imports.
        </p>

        <div className="auth-tabs" role="tablist">
          <button
            type="button"
            className={`auth-tab ${mode === "login" ? "active" : ""}`}
            onClick={() => {
              setMode("login");
              setError("");
            }}
          >
            Login
          </button>
          <button
            type="button"
            className={`auth-tab ${mode === "register" ? "active" : ""}`}
            onClick={() => {
              setMode("register");
              setError("");
            }}
          >
            Create Account
          </button>
        </div>

        {error && (
          <div className="alert alert-error" role="alert">
            <AlertCircle size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit}>
          {mode === "register" && (
            <div className="field">
              <label htmlFor="auth-name">Full Name</label>
              <input
                id="auth-name"
                className="input"
                type="text"
                required
                minLength={2}
                placeholder="e.g., Manogna Bethapudi"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
              />
            </div>
          )}

          <div className="field">
            <label htmlFor="auth-email">Email Address</label>
            <input
              id="auth-email"
              className="input"
              type="email"
              required
              placeholder="researcher@university.edu"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </div>

          <div className="field">
            <label htmlFor="auth-password">Password</label>
            <input
              id="auth-password"
              className="input"
              type="password"
              required
              minLength={mode === "register" ? 8 : 1}
              placeholder={mode === "register" ? "Minimum 8 characters" : "Enter your password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </div>

          <button
            type="submit"
            className="btn btn-primary"
            style={{ width: "100%", marginTop: "0.4rem" }}
            disabled={submitting}
          >
            {submitting && <Loader2 size={16} className="spin" />}
            <span>
              {submitting
                ? "Please wait..."
                : mode === "login"
                ? "Sign In"
                : "Register & Sign In"}
            </span>
          </button>
        </form>
      </div>
    </div>
  );
}
