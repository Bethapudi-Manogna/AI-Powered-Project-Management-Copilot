const PREFS_KEY = "pm_copilot_preferences";
export const PREFS_EVENT = "pm-preferences-change";

export const DEFAULT_PREFERENCES = {
  defaultRoute: "/dashboard",
  compactTables: false,
};

export const VALID_DEFAULT_ROUTES = [
  { value: "/dashboard", label: "Dashboard" },
  { value: "/projects", label: "Projects" },
  { value: "/tasks", label: "Task Management" },
  { value: "/documents", label: "Project Documents" },
  { value: "/copilot", label: "AI Project Assistant" },
  { value: "/risk-analysis", label: "Risk Analysis" },
  { value: "/reports", label: "Project Reports" },
];

/** Read persisted browser-local UI preferences safely. */
export function getPreferences() {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return { ...DEFAULT_PREFERENCES };
    const parsed = JSON.parse(raw);
    const validRoutes = new Set(VALID_DEFAULT_ROUTES.map((r) => r.value));
    return {
      defaultRoute: validRoutes.has(parsed.defaultRoute)
        ? parsed.defaultRoute
        : DEFAULT_PREFERENCES.defaultRoute,
      compactTables: Boolean(parsed.compactTables),
    };
  } catch {
    return { ...DEFAULT_PREFERENCES };
  }
}

/** Save browser-local UI preferences and notify listeners. */
export function savePreferences(nextPrefs) {
  const sanitized = {
    defaultRoute: VALID_DEFAULT_ROUTES.some((r) => r.value === nextPrefs.defaultRoute)
      ? nextPrefs.defaultRoute
      : DEFAULT_PREFERENCES.defaultRoute,
    compactTables: Boolean(nextPrefs.compactTables),
  };
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(sanitized));
    window.dispatchEvent(new CustomEvent(PREFS_EVENT, { detail: sanitized }));
  } catch {
    // Ignore storage failures in restricted test/browser contexts
  }
  return sanitized;
}

/** Restore browser-local UI preferences to defaults. */
export function resetPreferences() {
  return savePreferences(DEFAULT_PREFERENCES);
}
