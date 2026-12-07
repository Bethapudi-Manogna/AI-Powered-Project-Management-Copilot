import { Navigate, Route, Routes } from "react-router-dom";
import { Loader2 } from "lucide-react";
import { Layout } from "./components/Layout.jsx";
import { useAuth } from "./context/AuthContext.jsx";
import { AuthPage } from "./pages/AuthPage.jsx";
import { CopilotPage } from "./pages/CopilotPage.jsx";
import { DashboardPage } from "./pages/DashboardPage.jsx";
import { DocumentsPage } from "./pages/DocumentsPage.jsx";
import { ProjectsPage } from "./pages/ProjectsPage.jsx";
import { ReportsPage } from "./pages/ReportsPage.jsx";
import { RiskAnalysisPage } from "./pages/RiskAnalysisPage.jsx";
import { SettingsPage } from "./pages/SettingsPage.jsx";
import { TasksPage } from "./pages/TasksPage.jsx";

function ProtectedRoutes() {
  const { user, loading } = useAuth();

  if (loading) {
    return (
      <div className="loading-box" style={{ minHeight: "100vh" }}>
        <Loader2 size={24} className="spin" />
        <span>Verifying session...</span>
      </div>
    );
  }

  if (!user) {
    return <AuthPage />;
  }

  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<Navigate to="/dashboard" replace />} />
        <Route path="/dashboard" element={<DashboardPage />} />
        <Route path="/projects" element={<ProjectsPage />} />
        <Route path="/tasks" element={<TasksPage />} />
        <Route path="/documents" element={<DocumentsPage />} />
        <Route path="/copilot" element={<CopilotPage />} />
        <Route path="/risk-analysis" element={<RiskAnalysisPage />} />
        <Route path="/reports" element={<ReportsPage />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="*" element={<Navigate to="/dashboard" replace />} />
      </Route>
    </Routes>
  );
}

export default function App() {
  return <ProtectedRoutes />;
}
