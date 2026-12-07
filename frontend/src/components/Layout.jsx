import { useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  AlertTriangle,
  Bot,
  CheckSquare,
  FileBarChart2,
  FileText,
  FolderKanban,
  LayoutDashboard,
  LogOut,
  Menu,
  Settings,
  Sparkles,
  User,
  X,
} from "lucide-react";
import { useAuth } from "../context/AuthContext.jsx";

const NAV_ITEMS = [
  { to: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { to: "/projects", label: "Projects", icon: FolderKanban },
  { to: "/tasks", label: "Tasks", icon: CheckSquare },
  { to: "/documents", label: "Documents", icon: FileText },
  { to: "/copilot", label: "AI Copilot", icon: Bot },
  { to: "/risk-analysis", label: "Risk Analysis", icon: AlertTriangle },
  { to: "/reports", label: "Reports", icon: FileBarChart2 },
  { to: "/settings", label: "Settings", icon: Settings },
];

export function Layout() {
  const { user, logout } = useAuth();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);
  const location = useLocation();

  const currentNav = NAV_ITEMS.find((item) => location.pathname.startsWith(item.to));

  const handleLogout = async () => {
    setLoggingOut(true);
    try {
      await logout();
    } finally {
      setLoggingOut(false);
    }
  };

  return (
    <div className="app-shell">
      <div
        className={`sidebar-overlay ${sidebarOpen ? "open" : ""}`}
        onClick={() => setSidebarOpen(false)}
      />
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="sidebar-brand">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <h1 className="sidebar-brand-title">
              <Sparkles size={18} color="#60a5fa" />
              PM Copilot
            </h1>
            {sidebarOpen && (
              <button
                type="button"
                className="btn btn-sm"
                style={{ background: "transparent", color: "#94a3b8", padding: "0.2rem" }}
                onClick={() => setSidebarOpen(false)}
                aria-label="Close navigation"
              >
                <X size={18} />
              </button>
            )}
          </div>
          <div className="sidebar-brand-sub">AI Project Management · Phase 6</div>
        </div>

        <nav className="sidebar-nav" aria-label="Sidebar navigation">
          {NAV_ITEMS.map(({ to, label, icon: Icon, tag }) => (
            <NavLink
              key={to}
              to={to}
              onClick={() => setSidebarOpen(false)}
              className={({ isActive }) => `nav-item ${isActive ? "active" : ""}`}
            >
              <span className="nav-item-left">
                <Icon size={17} />
                <span>{label}</span>
              </span>
              {tag && <span className="nav-phase-tag">{tag}</span>}
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div>Database: MongoDB Atlas</div>
          <div style={{ marginTop: "0.2rem", color: "#64748b" }}>pm_copilot · v0.6.0</div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="btn mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={18} />
            </button>
            <h2 className="topbar-title">{currentNav ? currentNav.label : "Workspace"}</h2>
          </div>

          <div className="topbar-right">
            <div className="user-pill">
              <User size={15} color="#2563eb" />
              <span>{user?.full_name || user?.email}</span>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleLogout}
              disabled={loggingOut}
            >
              <LogOut size={15} />
              <span>{loggingOut ? "Signing out..." : "Logout"}</span>
            </button>
          </div>
        </header>

        <main className="content-wrap">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
