export function resolveApiBase(rawValue = import.meta.env.VITE_API_BASE_URL) {
  const cleaned = String(rawValue || "").trim().replace(/\/+$/, "");
  if (!cleaned) return "/api/v1";
  if (cleaned === "/api/v1" || cleaned.endsWith("/api/v1")) return cleaned;
  if (/^https?:\/\//i.test(cleaned)) {
    return `${cleaned}/api/v1`;
  }
  return cleaned;
}

const API_BASE = resolveApiBase();
const TOKEN_KEY = "pm_copilot_token";

export function getStoredToken() {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token) {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

export class ApiError extends Error {
  constructor(message, status, detail) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

function isColdStartStatus(status) {
  return status === 502 || status === 504;
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchWithColdStartRetry(url, fetchOptions) {
  const method = String(fetchOptions.method || "GET").toUpperCase();
  const canRetry = method === "GET";
  try {
    const response = await fetch(url, fetchOptions);
    if (canRetry && isColdStartStatus(response.status)) {
      await delay(1500);
      return await fetch(url, fetchOptions);
    }
    return response;
  } catch (err) {
    if (canRetry && import.meta.env.MODE !== "test") {
      await delay(1500);
      return await fetch(url, fetchOptions);
    }
    throw err;
  }
}

async function apiRequest(path, options = {}) {
  const token = getStoredToken();
  const headers = new Headers(options.headers || {});
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(options.body instanceof FormData) && options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response;
  try {
    response = await fetchWithColdStartRetry(`${API_BASE}${path}`, {
      ...options,
      headers,
    });
  } catch {
    throw new ApiError(
      "Unable to reach the backend service. If using free-tier hosting, it may be waking up—please wait a few seconds and retry.",
      0,
      null
    );
  }

  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    let message = isColdStartStatus(response.status)
      ? "Backend service is starting up (cold start). Please retry in a few seconds."
      : `Request failed (${response.status})`;
    if (data && typeof data === "object") {
      if (typeof data.detail === "string") {
        message = data.detail;
      } else if (data.detail && typeof data.detail.message === "string") {
        message = data.detail.message;
      } else if (Array.isArray(data.detail) && data.detail.length > 0) {
        message = data.detail.map((d) => d.msg).join("; ");
      }
    }
    throw new ApiError(message, response.status, data?.detail);
  }

  return data;
}

export const healthApi = {
  check: () => apiRequest("/health"),
};

export const authApi = {
  register: (payload) =>
    apiRequest("/auth/register", { method: "POST", body: JSON.stringify(payload) }),
  login: (payload) =>
    apiRequest("/auth/login", { method: "POST", body: JSON.stringify(payload) }),
  logout: () => apiRequest("/auth/logout", { method: "POST" }),
  me: () => apiRequest("/auth/me"),
  updateProfile: (payload) =>
    apiRequest("/auth/me", { method: "PATCH", body: JSON.stringify(payload) }),
  changePassword: (payload) =>
    apiRequest("/auth/change-password", { method: "POST", body: JSON.stringify(payload) }),
};

export const projectsApi = {
  list: () => apiRequest("/projects"),
  create: (payload) =>
    apiRequest("/projects", { method: "POST", body: JSON.stringify(payload) }),
  update: (id, payload) =>
    apiRequest(`/projects/${id}`, { method: "PATCH", body: JSON.stringify(payload) }),
  remove: (id) => apiRequest(`/projects/${id}`, { method: "DELETE" }),
};

export const tasksApi = {
  list: (params = {}) => {
    const query = new URLSearchParams();
    Object.entries(params).forEach(([key, val]) => {
      if (val !== undefined && val !== null && val !== "" && val !== false) {
        query.set(key, String(val));
      }
    });
    const qs = query.toString();
    return apiRequest(`/tasks${qs ? `?${qs}` : ""}`);
  },
  create: (payload) =>
    apiRequest("/tasks", { method: "POST", body: JSON.stringify(payload) }),
  update: (id, payload) =>
    apiRequest(`/tasks/${id}`, { method: "PATCH", body: JSON.stringify(payload) }),
  remove: (id) => apiRequest(`/tasks/${id}`, { method: "DELETE" }),
  uploadCsv: (projectId, file, skipInvalid = false) => {
    const formData = new FormData();
    formData.append("file", file);
    return apiRequest(
      `/tasks/upload-csv?project_id=${encodeURIComponent(projectId)}&skip_invalid=${skipInvalid}`,
      { method: "POST", body: formData }
    );
  },
  templateUrl: `${API_BASE}/tasks/csv-template`,
};

export const dashboardApi = {
  summary: (projectId = "") =>
    apiRequest(
      `/dashboard/summary${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`
    ),
};

export const mlApi = {
  benchmark: () => apiRequest("/ml/benchmark"),
  projectRisk: (projectId) => apiRequest(`/ml/projects/${encodeURIComponent(projectId)}/risk`),
  explainTask: (taskId) => apiRequest(`/ml/tasks/${encodeURIComponent(taskId)}/explain`),
  predictWhatIf: (payload) =>
    apiRequest("/ml/predict-what-if", { method: "POST", body: JSON.stringify(payload) }),
};

export const documentsApi = {
  list: (projectId = "") =>
    apiRequest(
      `/documents${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`
    ),
  upload: (projectId, file) => {
    const formData = new FormData();
    formData.append("file", file);
    return apiRequest(`/documents/upload?project_id=${encodeURIComponent(projectId)}`, {
      method: "POST",
      body: formData,
    });
  },
  detail: (docId) => apiRequest(`/documents/${encodeURIComponent(docId)}`),
  remove: (docId) => apiRequest(`/documents/${encodeURIComponent(docId)}`, { method: "DELETE" }),
};

export const ragApi = {
  search: (payload) =>
    apiRequest("/rag/search", { method: "POST", body: JSON.stringify(payload) }),
  ask: (payload) =>
    apiRequest("/rag/ask", { method: "POST", body: JSON.stringify(payload) }),
  projectInsights: (projectId) =>
    apiRequest(`/rag/projects/${encodeURIComponent(projectId)}/insights`),
  benchmark: () => apiRequest("/rag/benchmark"),
};

export const chatApi = {
  ask: (payload) =>
    apiRequest("/chat/ask", { method: "POST", body: JSON.stringify(payload) }),
  history: (projectId = "") =>
    apiRequest(
      `/chat/history${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`
    ),
  clearHistory: (projectId = "") =>
    apiRequest(
      `/chat/history${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`,
      { method: "DELETE" }
    ),
  geminiStatus: () => apiRequest("/chat/gemini-status"),
  verifyGemini: () => apiRequest("/chat/verify-gemini", { method: "POST" }),
};

async function downloadReportFile(path, filename) {
  const token = getStoredToken();
  const headers = new Headers();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const res = await fetch(`${API_BASE}${path}`, { headers });
  if (!res.ok) {
    throw new Error(`Export failed with status ${res.status}`);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export const analyticsApi = {
  overview: (projectId = "") =>
    apiRequest(
      `/analytics/overview${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`
    ),
  downloadCsv: (projectId = "") =>
    downloadReportFile(
      `/reports/export/csv${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`,
      "pm_copilot_report.csv"
    ),
  downloadPdf: (projectId = "") =>
    downloadReportFile(
      `/reports/export/pdf${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`,
      "pm_copilot_report.pdf"
    ),
};
