// @vitest-environment jsdom
import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.jsx";
import { resolveApiBase } from "./api/client.js";
import { AuthProvider } from "./context/AuthContext.jsx";
import { ToastProvider } from "./context/ToastContext.jsx";

function createMemoryStorage() {
  const store = new Map();
  return {
    getItem: (key) => (store.has(key) ? store.get(key) : null),
    setItem: (key, value) => store.set(key, String(value)),
    removeItem: (key) => store.delete(key),
    clear: () => store.clear(),
  };
}

beforeEach(() => {
  if (!globalThis.ResizeObserver) {
    globalThis.ResizeObserver = class ResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    };
  }
  // Node 26 exposes an uninitialized localStorage getter without --localstorage-file
  if (!globalThis.localStorage || typeof globalThis.localStorage.getItem !== "function") {
    const memStorage = createMemoryStorage();
    Object.defineProperty(globalThis, "localStorage", {
      value: memStorage,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(window, "localStorage", {
      value: memStorage,
      configurable: true,
      writable: true,
    });
  }
});

afterEach(() => {
  cleanup();
  globalThis.localStorage?.clear();
  vi.restoreAllMocks();
});

describe("Phase 3 Frontend Shell", () => {
  it("renders login and registration screen when unauthenticated", async () => {
    render(
      <MemoryRouter>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );

    expect(await screen.findByText(/AI-Powered PM Copilot/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Login$/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Create Account/i })).toBeInTheDocument();
  });

  it("renders all 8 sidebar navigation links when authenticated", async () => {
    localStorage.setItem("pm_copilot_token", "fake-jwt-token");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
      const target = String(url);
      if (target.endsWith("/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            full_name: "Manogna Researcher",
            email: "manogna@example.com",
            role: "researcher",
            created_at: "2026-12-07T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.includes("/documents")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (target.endsWith("/projects")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          kpis: {
            total_projects: 0,
            active_projects: 0,
            total_tasks: 0,
            completed_tasks: 0,
            in_progress_tasks: 0,
            blocked_tasks: 0,
            overdue_tasks: 0,
            due_soon_tasks: 0,
            completion_rate: 0,
            avg_progress: 0,
          },
          status_breakdown: [],
          priority_breakdown: [],
          project_progress: [],
          overdue_task_list: [],
          upcoming_deadlines: [],
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      );
    });

    render(
      <MemoryRouter initialEntries={["/documents"]}>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("Manogna Researcher")).toBeInTheDocument();
    });

    const expectedNavLabels = [
      "Dashboard",
      "Projects",
      "Tasks",
      "Documents",
      "AI Copilot",
      "Risk Analysis",
      "Reports",
      "Settings",
    ];
    for (const label of expectedNavLabels) {
      expect(screen.getAllByText(label).length).toBeGreaterThanOrEqual(1);
    }

    expect(
      await screen.findByRole("heading", { name: /^Project Documents$/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Upload Document$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Project Documents \(0\)$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /Ask Your Documents/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Advanced Options/i })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Search Chunks/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/Hybrid RAG/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/BM25/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/ChromaDB/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/MongoDB Atlas/i)).not.toBeInTheDocument();
  });

  it("renders Copilot Markdown headings, tables, sanitized terminology, and expandable citations", async () => {
    localStorage.setItem("pm_copilot_token", "fake-jwt-token");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
      const target = String(url);
      if (target.endsWith("/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            full_name: "Manogna Researcher",
            email: "manogna@example.com",
            role: "researcher",
            created_at: "2026-12-07T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/chat/ask") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            session_id: "sess-1",
            message: "Summarize risks",
            answer:
              "### Weekly Status\n\n**Priority focus** via LogisticRegression v2 on JOSSE Jira data:\n\n- Unblock API migration\n\n| Task | Status |\n| --- | --- |\n| Auth Setup | Blocked |",
            answer_mode: "gemini",
            gemini_configured: true,
            project_id: null,
            citations: [
              {
                citation_label: "[charter.pdf, p.2]",
                document_id: "d1",
                filename: "charter.pdf",
                page_number: 2,
                chunk_id: "c1",
                excerpt: "Milestone 2 baseline requires staging verification before release.",
                score: 0.91,
              },
            ],
            dashboard_snapshot: {
              project_count: 1,
              total_tasks: 5,
              completed_tasks: 1,
              blocked_tasks: 1,
              overdue_tasks: 1,
              avg_progress: 40,
            },
            ml_snapshot: {
              project_risk_level: "High",
              project_risk_score: 0.62,
              high_risk_tasks: 2,
              critical_risk_tasks: 1,
              model_name: "LogisticRegression (v2)",
            },
            shap_highlights: [
              {
                task_title: "Auth Setup",
                effort_overrun_probability: 0.68,
                risk_level: "High",
                top_drivers: ["Planned Effort (+0.210)"],
              },
            ],
            recommendations: [
              {
                category: "Scope Sizing",
                severity: "high",
                title: "Decompose high-effort task",
                action: "Split into smaller checkpoints.",
                rationale: "Planned effort increased overrun log-odds by +0.210 (SHAP).",
              },
            ],
            created_at: "2026-12-18T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify([]), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });

    render(
      <MemoryRouter initialEntries={["/copilot"]}>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );

    expect(
      await screen.findByRole("heading", { name: /^AI Project Assistant$/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Advanced/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /New Session/i })).toBeInTheDocument();

    const input = screen.getByPlaceholderText(/Ask about project progress, tasks, risks, or documents/i);
    fireEvent.change(input, { target: { value: "Summarize risks" } });
    fireEvent.click(screen.getByRole("button", { name: /Send/i }));

    expect(await screen.findByRole("heading", { name: /Weekly Status/i })).toBeInTheDocument();
    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.getByText(/Live Data/i)).toBeInTheDocument();
    expect(screen.getByText(/^Uploaded baseline documents$/i)).toBeInTheDocument();
    expect(screen.queryByText(/^AI Response$/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/LogisticRegression/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/JOSSE/i)).not.toBeInTheDocument();

    const sourceChip = screen.getByRole("button", { name: /charter\.pdf, p\.2/i });
    expect(screen.queryByText(/Milestone 2 baseline requires staging verification/i)).not.toBeInTheDocument();
    fireEvent.click(sourceChip);
    expect(await screen.findByText(/Milestone 2 baseline requires staging verification/i)).toBeInTheDocument();
  });

  it("renders Project Reports with open-task risk consistency, More Export Options, and About Estimates", async () => {
    localStorage.setItem("pm_copilot_token", "fake-jwt-token");
    const sampleTasks = [
      ...Array.from({ length: 14 }, (_, idx) => ({
        task_id: `open-${idx}`,
        task_code: `T-${idx + 1}`,
        title: idx === 0 ? "Verify Gantt Rendering" : `Open Task ${idx + 1}`,
        project_id: "p1",
        project_name: "Demo",
        assignee: "Alice",
        status: "in_progress",
        priority: "high",
        start_date: "2026-12-01",
        deadline: "2026-12-10",
        duration_days: 10,
        progress: 40,
        is_overdue: false,
        risk_level: "Medium",
        effort_overrun_probability: 0.38,
        dependencies: [],
      })),
      {
        task_id: "done-1",
        task_code: "T-15",
        title: "Completed Milestone Task",
        project_id: "p1",
        project_name: "Demo",
        assignee: "Bob",
        status: "completed",
        priority: "low",
        start_date: "2026-11-20",
        deadline: "2026-11-25",
        duration_days: 5,
        progress: 100,
        is_overdue: false,
        risk_level: "Low",
        effort_overrun_probability: 0.12,
        dependencies: [],
      },
    ];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
      const target = String(url);
      if (target.endsWith("/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            full_name: "Manogna Researcher",
            email: "manogna@example.com",
            role: "researcher",
            created_at: "2026-12-07T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/projects")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (target.includes("/analytics/overview")) {
        return new Response(
          JSON.stringify({
            kpis: {
              total_projects: 1,
              active_projects: 1,
              total_tasks: 15,
              open_tasks: 14,
              completed_tasks: 1,
              in_progress_tasks: 14,
              blocked_tasks: 0,
              overdue_tasks: 0,
              due_soon_tasks: 1,
              completion_rate: 6.7,
              avg_progress: 44,
              total_planned_hours: 120,
            },
            status_breakdown: [],
            priority_breakdown: [],
            risk_distribution: [
              { label: "Low", count: 1 },
              { label: "Medium", count: 14 },
            ],
            open_risk_distribution: [
              { label: "Low", count: 0 },
              { label: "Medium", count: 14 },
            ],
            overdue_by_priority: [],
            workload_by_assignee: [],
            project_progress: [],
            gantt_timeline: sampleTasks,
            model_limitations: {
              model_name: "LogisticRegression (v2)",
              holdout_test_roc_auc: 0.6138,
              holdout_test_pr_auc: 0.422,
              holdout_test_fpr: 0.7072,
              disclaimer: "Advisory effort-overrun probabilities.",
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify({}), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });

    render(
      <MemoryRouter initialEntries={["/reports"]}>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );

    expect(
      await screen.findByRole("heading", { name: /^Project Reports$/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Export PDF/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Export CSV/i })).toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: /Export JSON Data/i })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /More Export Options/i }));
    expect(screen.getByRole("menuitem", { name: /Export JSON Data/i })).toBeInTheDocument();

    expect(screen.getByRole("heading", { name: /^Team Workload$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Task Risk Distribution$/i })).toBeInTheDocument();
    expect(screen.getByText(/Open tasks \(14\) · 1 completed excluded/i)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Schedule Health by Priority$/i })).toBeInTheDocument();
    expect(screen.getByText(/Verify Gantt Rendering/i)).toBeInTheDocument();

    expect(screen.queryByRole("region", { name: /Prediction limitations/i })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Prediction limitations/i }));
    expect(screen.getByRole("region", { name: /Prediction limitations/i })).toBeInTheDocument();
    expect(screen.queryByText(/Phase 5/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Phase 7/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Phase 9/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/ROC-AUC/i)).not.toBeInTheDocument();
  });

  it("renders Risk Analysis cleanly by default and preserves research mode via query flag", async () => {
    localStorage.setItem("pm_copilot_token", "fake-jwt-token");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
      const target = String(url);
      if (target.endsWith("/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            full_name: "Manogna Researcher",
            email: "manogna@example.com",
            role: "researcher",
            created_at: "2026-12-07T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/projects")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (target.endsWith("/ml/benchmark")) {
        return new Response(
          JSON.stringify({
            experiment: "Phase 4",
            dataset: "JOSSE Raw Jira CSVs",
            target_definition: "Time Spent > Original Estimate",
            distinction_note: "Predicts Effort Overrun risk separately from Due Date overdue status.",
            selected_model: "RandomForest",
            selection_criterion: "Validation PR-AUC",
            risk_thresholds: { medium: 0.3, high: 0.55, critical: 0.75 },
            dataset_summary: { final_clean_rows: 4048, overrun_rate: 0.2376 },
            models: {},
            global_shap_importance: [],
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify({}), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });

    const { unmount } = render(
      <MemoryRouter initialEntries={["/risk-analysis"]}>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );

    expect(await screen.findByRole("button", { name: /Project Risk/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /What-If Simulator/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Risk Analysis$/i, level: 3 })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Research Benchmark/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/JOSSE/i)).not.toBeInTheDocument();

    unmount();
    render(
      <MemoryRouter initialEntries={["/risk-analysis?research=1"]}>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );
    expect(await screen.findByRole("button", { name: /Research Benchmark/i })).toBeInTheDocument();
  });
});

describe("Stage 2 UI Refinements & Core Pages", () => {
  it("renders SettingsPage with editable profile, password change validation, preferences, and collapsed diagnostics", async () => {
    localStorage.setItem("pm_copilot_token", "fake-jwt-token");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
      const target = String(url);
      if (target.endsWith("/auth/me") && init?.method === "PATCH") {
        const body = JSON.parse(String(init.body || "{}"));
        return new Response(
          JSON.stringify({
            id: "u1",
            full_name: body.full_name,
            email: "manogna@example.com",
            role: "researcher",
            created_at: "2026-12-07T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            full_name: "Manogna Researcher",
            email: "manogna@example.com",
            role: "researcher",
            created_at: "2026-12-07T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/auth/change-password") && init?.method === "POST") {
        const body = JSON.parse(String(init.body || "{}"));
        if (body.current_password === "WrongPass!") {
          return new Response(JSON.stringify({ detail: "Current password is incorrect." }), {
            status: 400,
            headers: { "content-type": "application/json" },
          });
        }
        return new Response(
          JSON.stringify({
            message: "Password updated successfully. Active session refreshed.",
            access_token: "rotated-jwt-token",
            token_type: "bearer",
            expires_in_minutes: 60,
            user: {
              id: "u1",
              full_name: "Manogna Updated",
              email: "manogna@example.com",
              role: "researcher",
              created_at: "2026-12-07T00:00:00Z",
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/health")) {
        return new Response(JSON.stringify({ detail: "Service health probe failed" }), {
          status: 503,
          headers: { "content-type": "application/json" },
        });
      }
      if (target.endsWith("/chat/gemini-status")) {
        return new Response(
          JSON.stringify({ configured: true, model: "gemini-3.5-flash-lite" }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify({}), { status: 200, headers: { "content-type": "application/json" } });
    });

    render(
      <MemoryRouter initialEntries={["/settings"]}>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );

    expect(await screen.findByRole("heading", { name: /^My Profile$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Account & Security$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Preferences$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Service Availability$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Advanced System Information$/i })).toBeInTheDocument();

    // Profile name edit & persistence
    const nameInput = screen.getByLabelText(/Full Name/i);
    fireEvent.change(nameInput, { target: { value: "Manogna Updated" } });
    fireEvent.click(screen.getByRole("button", { name: /Save Profile/i }));
    expect(await screen.findByText(/Profile name saved\./i)).toBeInTheDocument();
    expect(screen.getByText("Manogna Updated")).toBeInTheDocument();

    // Password visibility toggle + mismatch client validation
    const curPwInput = screen.getByLabelText(/^Current Password$/i);
    const newPwInput = screen.getByLabelText(/^New Password$/i);
    const confirmPwInput = screen.getByLabelText(/^Confirm New Password$/i);
    expect(curPwInput).toHaveAttribute("type", "password");
    fireEvent.click(screen.getByRole("button", { name: /Show current password/i }));
    expect(curPwInput).toHaveAttribute("type", "text");

    fireEvent.change(curPwInput, { target: { value: "WrongPass!" } });
    fireEvent.change(newPwInput, { target: { value: "NewStrongPass123!" } });
    fireEvent.change(confirmPwInput, { target: { value: "DifferentPass123!" } });
    fireEvent.click(screen.getByRole("button", { name: /Update Password/i }));
    expect(await screen.findByText(/New password and confirmation do not match\./i)).toBeInTheDocument();

    // Server current password error feedback
    fireEvent.change(confirmPwInput, { target: { value: "NewStrongPass123!" } });
    fireEvent.click(screen.getByRole("button", { name: /Update Password/i }));
    expect((await screen.findAllByText(/Current password is incorrect\./i)).length).toBeGreaterThanOrEqual(1);

    // Valid password change updates stored JWT cleanly
    fireEvent.change(curPwInput, { target: { value: "OldStrongPass123!" } });
    fireEvent.click(screen.getByRole("button", { name: /Update Password/i }));
    expect((await screen.findAllByText(/Password updated successfully/i)).length).toBeGreaterThanOrEqual(1);
    expect(localStorage.getItem("pm_copilot_token")).toBe("rotated-jwt-token");

    // Actual service error is surfaced cleanly in Service Availability
    const alerts = await screen.findAllByText(/Service health probe failed/i);
    expect(alerts.length).toBeGreaterThanOrEqual(1);

    // Internal implementation details stay hidden until Advanced System Information is expanded
    expect(screen.queryByText(/FastAPI Backend/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/MongoDB Atlas/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Gemini API Key/i)).not.toBeInTheDocument();

    // Toggle real browser preference
    const compactToggle = screen.getByRole("checkbox", { name: /Use compact table row spacing/i });
    fireEvent.click(compactToggle);
    expect(compactToggle).toBeChecked();

    // Expand diagnostics
    fireEvent.click(screen.getByRole("button", { name: /Show Advanced System Information/i }));
    expect(await screen.findByText(/FastAPI Backend/i)).toBeInTheDocument();
    expect(screen.getByText(/MongoDB Atlas/i)).toBeInTheDocument();
    expect(screen.getByText(/Gemini API Key/i)).toBeInTheDocument();
  });

  it("renders DocumentsPage with Sources, short excerpt, expandable full text, and Advanced Options", async () => {
    localStorage.setItem("pm_copilot_token", "fake-jwt-token");
    const longChunkText =
      "Phase 2 integration requires verifying every upstream microservice dependency, running automated contract checks across staging queues, and confirming database backup policies prior to production deployment window completion.";

    vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
      const target = String(url);
      if (target.endsWith("/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            full_name: "Manogna Researcher",
            email: "manogna@example.com",
            role: "researcher",
            created_at: "2026-12-07T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/projects")) {
        return new Response(JSON.stringify([{ id: "p1", name: "Core Project", status: "active" }]), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (target.includes("/documents")) {
        return new Response(
          JSON.stringify([
            {
              id: "d1",
              filename: "spec.pdf",
              project_name: "Core Project",
              page_count: 3,
              chunk_count: 6,
              file_size_bytes: 2048,
            },
          ]),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/rag/ask")) {
        return new Response(
          JSON.stringify({
            question: "What is the scope?",
            answer: "## Scope Summary\n\n- Verify **staging** contracts `[spec.pdf, p.1]`.",
            answer_mode: "gemini",
            gemini_configured: true,
            retrieval_mode: "hybrid",
            citations: [
              {
                citation_label: "[spec.pdf, p.1]",
                document_id: "d1",
                filename: "spec.pdf",
                page_number: 1,
                chunk_id: "ch1",
                excerpt: "Phase 2 integration requires verifying every upstream microservice dependency...",
                score: 0.9,
              },
            ],
            retrieved_chunks: [
              {
                chunk_id: "ch1",
                document_id: "d1",
                filename: "spec.pdf",
                page_number: 1,
                chunk_index: 0,
                text: longChunkText,
                bm25_score: 0.8,
                semantic_score: 0.85,
                rrf_score: 0.9,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify({}), { status: 200, headers: { "content-type": "application/json" } });
    });

    render(
      <MemoryRouter initialEntries={["/documents"]}>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );

    expect(await screen.findByRole("button", { name: /^Upload Document$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Project Documents \(1\)$/i })).toBeInTheDocument();

    const input = await screen.findByPlaceholderText(/Ask about deliverables/i);
    fireEvent.change(input, { target: { value: "What is the scope?" } });
    fireEvent.click(screen.getByRole("button", { name: /Ask Documents/i }));

    expect(await screen.findByRole("heading", { name: /^Scope Summary$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Sources \(1\)$/i })).toBeInTheDocument();
    expect(screen.getByText(/Page 1/i)).toBeInTheDocument();
    expect(screen.queryByText(/prior to production deployment window completion/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Show full text/i }));
    expect(screen.getByText(/prior to production deployment window completion/i)).toBeInTheDocument();

    expect(screen.queryByText(/gemini-3\.5-flash-lite/i)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Advanced Options/i }));
    expect(screen.getByRole("button", { name: /Search Chunks/i })).toBeInTheDocument();
  });

  it("renders ProjectsPage cleanly when authenticated", async () => {
    localStorage.setItem("pm_copilot_token", "fake-jwt-token");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
      const target = String(url);
      if (target.endsWith("/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            full_name: "Manogna Researcher",
            email: "manogna@example.com",
            role: "researcher",
            created_at: "2026-12-07T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/projects")) {
        return new Response(
          JSON.stringify([
            {
              id: "p1",
              name: "Enterprise Upgrade",
              description: "Q4 rollout",
              status: "active",
              start_date: "2026-12-01",
              target_end_date: "2026-12-31",
              task_count: 3,
              completed_tasks: 1,
              overdue_tasks: 0,
              avg_progress: 33.3,
              planned_hours: 24,
            },
          ]),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify([]), { status: 200, headers: { "content-type": "application/json" } });
    });

    render(
      <MemoryRouter initialEntries={["/projects"]}>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );

    expect(await screen.findByText(/Enterprise Upgrade/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /New Project/i })).toBeInTheDocument();
  });

  it("requires delete confirmation before removing a task on TasksPage", async () => {
    localStorage.setItem("pm_copilot_token", "fake-jwt-token");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
      const target = String(url);
      if (target.endsWith("/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            full_name: "Manogna Researcher",
            email: "manogna@example.com",
            role: "researcher",
            created_at: "2026-12-07T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/projects")) {
        return new Response(JSON.stringify([{ id: "p1", name: "Alpha", status: "active" }]), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (target.includes("/tasks")) {
        return new Response(
          JSON.stringify([
            {
              id: "t1",
              project_id: "p1",
              project_name: "Alpha",
              task_code: "A-1",
              title: "Confirm Delete Modal Task",
              status: "todo",
              priority: "high",
              assignee: "Alice",
              deadline: "2026-12-20",
              planned_hours: 8,
              progress: 0,
              dependencies: [],
              is_overdue: false,
              days_remaining: 4,
            },
          ]),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify({}), { status: 200, headers: { "content-type": "application/json" } });
    });

    render(
      <MemoryRouter initialEntries={["/tasks"]}>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );

    expect(await screen.findByRole("heading", { name: /^Task Management$/i })).toBeInTheDocument();
    const delBtn = await screen.findByRole("button", { name: /Delete Confirm Delete Modal Task/i });
    fireEvent.click(delBtn);
    expect(await screen.findByRole("dialog", { name: /Delete Task/i })).toBeInTheDocument();
  });

  it("renders clean Dashboard and Sidebar without technical database footer text", async () => {
    localStorage.setItem("pm_copilot_token", "fake-jwt-token");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
      const target = String(url);
      if (target.endsWith("/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            full_name: "Manogna Researcher",
            email: "manogna@example.com",
            role: "researcher",
            created_at: "2026-12-07T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.includes("/analytics/overview")) {
        return new Response(
          JSON.stringify({
            kpis: {
              total_projects: 2,
              active_projects: 2,
              total_tasks: 5,
              completed_tasks: 2,
              in_progress_tasks: 2,
              blocked_tasks: 1,
              overdue_tasks: 1,
              due_soon_tasks: 1,
              completion_rate: 40,
              avg_progress: 55,
              total_planned_hours: 32,
            },
            status_breakdown: [],
            priority_breakdown: [],
            risk_distribution: [],
            overdue_by_priority: [],
            workload_by_assignee: [],
            project_progress: [],
            gantt_timeline: [],
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify([]), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });

    render(
      <MemoryRouter initialEntries={["/dashboard"]}>
        <ToastProvider>
          <AuthProvider>
            <App />
          </AuthProvider>
        </ToastProvider>
      </MemoryRouter>
    );

    expect(
      await screen.findByText(/Live project progress, task completion, workload, and upcoming deadlines/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/AI Project Management/i)).toBeInTheDocument();
    expect(screen.queryByText(/MongoDB Atlas/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/v0\.7\.0/i)).not.toBeInTheDocument();
  });

  it("normalizes production API URLs across Vercel and local proxy modes", () => {
    expect(resolveApiBase("")).toBe("/api/v1");
    expect(resolveApiBase("/api/v1/")).toBe("/api/v1");
    expect(resolveApiBase("https://pm-copilot-backend.onrender.com")).toBe(
      "https://pm-copilot-backend.onrender.com/api/v1"
    );
    expect(resolveApiBase("https://pm-copilot-backend.onrender.com/api/v1/")).toBe(
      "https://pm-copilot-backend.onrender.com/api/v1"
    );
  });
});
