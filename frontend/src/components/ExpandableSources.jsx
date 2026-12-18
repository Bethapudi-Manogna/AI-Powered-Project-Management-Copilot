import { useState } from "react";
import { ChevronDown, ChevronUp, FileText } from "lucide-react";
import { truncateExcerpt } from "../utils/textSanitizer.js";

/**
 * Renders document citations as Sources with filename, page number, short excerpt,
 * and expandable full source text (or compact expandable citation chips in chat).
 */
export function ExpandableSources({
  sources = [],
  title = "Sources",
  subtitle = "",
  compact = false,
}) {
  const [expandedIds, setExpandedIds] = useState(() => new Set());

  if (!sources || sources.length === 0) return null;

  const toggleId = (id) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  if (compact) {
    return (
      <div style={{ marginTop: "0.7rem", paddingTop: "0.6rem", borderTop: "1px solid #e2e8f0" }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "0.5rem",
            flexWrap: "wrap",
            marginBottom: "0.4rem",
          }}
        >
          <span style={{ fontSize: "0.78rem", fontWeight: 600, color: "#475569", display: "inline-flex", alignItems: "center", gap: "0.3rem" }}>
            <FileText size={13} color="#2563eb" />
            <span>
              {title} ({sources.length})
            </span>
          </span>
          {subtitle && (
            <span style={{ fontSize: "0.74rem", color: "#64748b" }}>{subtitle}</span>
          )}
        </div>

        <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
          {sources.map((src, idx) => {
            const key = src.chunk_id || `${src.filename}-${src.page_number}-${idx}`;
            const isOpen = expandedIds.has(key);
            return (
              <button
                key={key}
                type="button"
                className={`source-chip ${isOpen ? "active" : ""}`}
                aria-expanded={isOpen}
                onClick={() => toggleId(key)}
              >
                <span>{src.filename}, p.{src.page_number}</span>
                {isOpen ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
              </button>
            );
          })}
        </div>

        {sources.some((src, idx) => expandedIds.has(src.chunk_id || `${src.filename}-${src.page_number}-${idx}`)) && (
          <div style={{ display: "grid", gap: "0.45rem", marginTop: "0.5rem" }}>
            {sources.map((src, idx) => {
              const key = src.chunk_id || `${src.filename}-${src.page_number}-${idx}`;
              if (!expandedIds.has(key)) return null;
              const body = src.fullText || src.excerpt || "No source excerpt returned.";
              return (
                <div
                  key={`detail-${key}`}
                  style={{
                    background: "#ffffff",
                    border: "1px solid #cbd5e1",
                    borderRadius: "8px",
                    padding: "0.55rem 0.75rem",
                    fontSize: "0.8rem",
                    color: "#334155",
                  }}
                >
                  <div style={{ fontWeight: 600, color: "#1d4ed8", marginBottom: "0.2rem" }}>
                    {src.filename} — Page {src.page_number}
                  </div>
                  <div style={{ lineHeight: 1.5 }}>{body}</div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    );
  }

  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.5rem", marginBottom: "0.5rem", flexWrap: "wrap" }}>
        <h5 style={{ margin: 0, fontSize: "0.88rem" }}>
          {title} ({sources.length})
        </h5>
        {subtitle && (
          <span style={{ fontSize: "0.76rem", color: "#64748b" }}>{subtitle}</span>
        )}
      </div>
      <div style={{ display: "grid", gap: "0.55rem" }}>
        {sources.map((src, idx) => {
          const key = src.chunk_id || `${src.filename}-${src.page_number}-${idx}`;
          const fullText = (src.fullText || src.excerpt || "").trim();
          const shortExcerpt = truncateExcerpt(src.excerpt || fullText, 180);
          const hasMoreText = fullText.length > shortExcerpt.length + 5;
          const isOpen = expandedIds.has(key);

          return (
            <div
              key={key}
              style={{
                border: "1px solid #e2e8f0",
                borderRadius: "8px",
                padding: "0.7rem 0.9rem",
                fontSize: "0.84rem",
                background: "#ffffff",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", marginBottom: "0.3rem", flexWrap: "wrap" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
                  <span style={{ fontWeight: 600, color: "#0f172a" }}>{src.filename}</span>
                  <span className="badge badge-blue">Page {src.page_number}</span>
                </div>
                {hasMoreText && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    aria-expanded={isOpen}
                    onClick={() => toggleId(key)}
                  >
                    <span>{isOpen ? "Hide full text" : "Show full text"}</span>
                    {isOpen ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                  </button>
                )}
              </div>
              <div style={{ color: "#334155", lineHeight: 1.55 }}>
                {isOpen ? fullText : shortExcerpt}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
