/** Utilities for normalizing GFM Markdown and shielding user-facing copy from internal ML/RAG jargon. */

/**
 * Normalize line endings and ensure headings/tables have clean block spacing so GFM parses reliably.
 */
export function normalizeMarkdownText(raw) {
  if (!raw || typeof raw !== "string") return "";
  let text = raw.replace(/\r\n/g, "\n");
  // Ensure blank line before pipe-table header blocks if immediately preceded by prose
  text = text.replace(/([^\n])\n(\|[^\n]+\|\n\|[\s:-]+\|)/g, "$1\n\n$2");
  // Ensure space after markdown heading hashes (e.g., "###Heading" -> "### Heading")
  text = text.replace(/^(#{1,6})([^\s#])/gm, "$1 $2");
  return text.trim();
}

/**
 * Rewrite leaked internal model names, training datasets, or pipeline acronyms in standard AI output.
 */
export function sanitizeUserFacingText(raw) {
  if (!raw || typeof raw !== "string") return "";
  let text = raw;
  text = text.replace(/\s*\(via\s+(?:LogisticRegression|RandomForest|XGBoost)(?:\s*\(?v\d+\)?)?\)/gi, "");
  text = text.replace(/\bvia\s+(?:LogisticRegression|RandomForest|XGBoost)(?:\s*\(?v\d+\)?)?\b/gi, "using the risk model");
  text = text.replace(/\b(?:LogisticRegression|RandomForest|XGBoost)(?:\s*\(?v\d+\)?)?\b/g, "risk estimation model");
  text = text.replace(/\b(?:JOSSE\s+Raw\s+Jira\s+CSVs?|JOSSE\s+Jira\s+data|JOSSE\s+Jira|JOSSE)\b/gi, "historical project benchmarks");
  text = text.replace(/\btrained\s+on\s+Jira\s+effort\s+data\b/gi, "based on historical effort benchmarks");
  text = text.replace(/\bHybrid\s+RAG(?:\s*\([^)]*\))?/gi, "document search");
  text = text.replace(/\bReciprocal\s+Rank\s+Fusion\b|\bRRF\b|\bChromaDB\b|\bBM25\b/gi, "document search");
  text = text.replace(/\bTop\s+SHAP\s+Drivers\b/gi, "Key Risk Drivers");
  text = text.replace(/\bSHAP\s+explanations?\b/gi, "risk factor analysis");
  text = text.replace(/\bSHAP\s+values?\b/gi, "risk factor impacts");
  text = text.replace(/\bML\s+Effort[- ]Overrun\s+Summary\b/gi, "Effort-Overrun Risk Summary");
  text = text.replace(/\bML\s+Effort\s+Overrun\s+Risk\b/gi, "Effort-Overrun Risk");
  text = text.replace(/\s*\(SHAP\)/gi, "");
  text = text.replace(/\blog-odds\b/gi, "estimated risk score");
  text = text.replace(/\bGEMINI_API_KEY\b/g, "AI service credentials");
  text = text.replace(/in\s+`?\.env`?/g, "in workspace configuration");
  return text;
}

/**
 * Convert technical recommendation rationale strings into plain manager-friendly explanations.
 */
export function cleanRecommendationRationale(rationale) {
  if (!rationale || typeof rationale !== "string") return "";
  return sanitizeUserFacingText(rationale)
    .replace(/increased\s+overrun\s+estimated risk score\s+by/gi, "increased estimated overrun risk (impact:")
    .replace(/\.$/, (m) => (rationale.toLowerCase().includes("log-odds") ? ")." : m));
}

/**
 * Shorten long excerpts cleanly at word boundaries.
 */
export function truncateExcerpt(text, maxLength = 175) {
  if (!text || typeof text !== "string") return "";
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= maxLength) return clean;
  const sliced = clean.slice(0, maxLength);
  const lastSpace = sliced.lastIndexOf(" ");
  return `${(lastSpace > 80 ? sliced.slice(0, lastSpace) : sliced).trim()}...`;
}
