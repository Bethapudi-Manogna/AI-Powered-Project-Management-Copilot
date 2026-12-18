import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { normalizeMarkdownText, sanitizeUserFacingText } from "../utils/textSanitizer.js";

/** Renders structured GFM Markdown (headings, lists, bold text, tables, code) cleanly inside chat/document views. */
export function MarkdownContent({ content, sanitize = false }) {
  const prepared = normalizeMarkdownText(sanitize ? sanitizeUserFacingText(content) : content);
  if (!prepared) return null;

  return (
    <div className="markdown-body">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          table: ({ children }) => (
            <div className="table-wrap markdown-table-wrap">
              <table>{children}</table>
            </div>
          ),
          a: ({ href, children }) => (
            <a href={href} target="_blank" rel="noopener noreferrer" className="markdown-link">
              {children}
            </a>
          ),
        }}
      >
        {prepared}
      </ReactMarkdown>
    </div>
  );
}
