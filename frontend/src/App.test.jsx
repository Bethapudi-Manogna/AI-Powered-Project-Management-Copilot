// @vitest-environment jsdom
import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.jsx";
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
    expect(screen.getByRole("heading", { name: /Ask Your Documents/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Advanced Options/i })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Search Chunks/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/Hybrid RAG/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/BM25/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/ChromaDB/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/MongoDB Atlas/i)).not.toBeInTheDocument();
  });

  it("renders AI Copilot page integrated with project and retrieval selectors", async () => {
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
    expect(screen.getByRole("button", { name: /Send/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Advanced/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /New Session/i })).toBeInTheDocument();
    expect(screen.queryByText(/SHAP/i)).not.toBeInTheDocument();
  });

  it("renders Reports & Analytics page with Gantt timeline and PDF/CSV export buttons", async () => {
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
      if (target.includes("/analytics/overview")) {
        return new Response(
          JSON.stringify({
            kpis: {
              total_projects: 1,
              active_projects: 1,
              total_tasks: 1,
              completed_tasks: 0,
              in_progress_tasks: 1,
              blocked_tasks: 0,
              overdue_tasks: 0,
              due_soon_tasks: 1,
              completion_rate: 0,
              avg_progress: 40,
              total_planned_hours: 12,
            },
            status_breakdown: [],
            priority_breakdown: [],
            risk_distribution: [{ label: "Medium", count: 1 }],
            overdue_by_priority: [],
            workload_by_assignee: [],
            project_progress: [],
            gantt_timeline: [
              {
                task_id: "t1",
                task_code: "G-1",
                title: "Verify Gantt Rendering",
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
              },
            ],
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
      await screen.findByText(/Project Analytics, Gantt Timeline & Reports/i)
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Export PDF/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Export CSV/i })).toBeInTheDocument();
    expect(screen.getByText(/Verify Gantt Rendering/i)).toBeInTheDocument();
    expect(screen.getByText(/Prediction Limitations Note/i)).toBeInTheDocument();
    expect(screen.queryByText(/Phase 5/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Phase 7/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Phase 9/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/ROC-AUC/i)).not.toBeInTheDocument();
  });

  it("renders Risk Analysis page with ML benchmark data when authenticated", async () => {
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

    render(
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
  });
});

describe("Stage 1 UI Corrections & Core Pages", () => {
  it("renders SettingsPage error banner cleanly when /health fails", async () => {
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
      if (target.endsWith("/health")) {
        return new Response(JSON.stringify({ detail: "Service health probe failed" }), {
          status: 503,
          headers: { "content-type": "application/json" },
        });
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

    const toggleBtn = await screen.findByRole("button", { name: /Show System Status/i });
    fireEvent.click(toggleBtn);

    const alerts = await screen.findAllByText(/Service health probe failed/i);
    expect(alerts.length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole("alert")).toHaveTextContent(/Service health probe failed/i);
  });

  it("displays dynamic Gemini model badge and chunk search on DocumentsPage", async () => {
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
      if (target.endsWith("/chat/gemini-status")) {
        return new Response(
          JSON.stringify({ configured: true, model: "gemini-3.5-flash-lite", fallback_mode: "extractive_evidence" }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (target.endsWith("/rag/ask")) {
        return new Response(
          JSON.stringify({
            question: "What is the scope?",
            answer: "Verified scope [spec.pdf, p.1].",
            answer_mode: "gemini",
            gemini_configured: true,
            retrieval_mode: "hybrid",
            citations: [],
            retrieved_chunks: [],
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

    const input = await screen.findByPlaceholderText(/Ask about deliverables/i);
    fireEvent.change(input, { target: { value: "What is the scope?" } });
    fireEvent.click(screen.getByRole("button", { name: /Ask Documents/i }));

    expect(await screen.findByText(/AI \(gemini-3\.5-flash-lite\)/i)).toBeInTheDocument();
    expect(screen.queryByText(/Gemini 2\.5 Flash/i)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Advanced Options/i }));
    expect(screen.getByRole("button", { name: /Search Chunks/i })).toBeInTheDocument();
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
});
