const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api/v1";

/**
 * Fetch backend service readiness and dependency status.
 * @returns {Promise<object>}
 */
export async function fetchHealthStatus() {
  const response = await fetch(`${API_BASE}/health`);
  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }
  return response.json();
}
