import { Layers } from "lucide-react";

export function PlaceholderPage({ title, phase, description, plannedFeatures }) {
  return (
    <div className="card" style={{ maxWidth: "760px" }}>
      <div style={{ display: "flex", alignItems: "center", gap: "0.65rem", marginBottom: "0.65rem" }}>
        <Layers size={22} color="#2563eb" />
        <h3 className="card-title" style={{ fontSize: "1.2rem" }}>
          {title}
        </h3>
        <span className="badge badge-blue">{phase}</span>
      </div>
      <p style={{ color: "#475569", marginTop: 0 }}>{description}</p>

      <div className="alert alert-info" style={{ marginBottom: "1rem" }}>
        <span>
          This module is scheduled for <strong>{phase}</strong>. No placeholder or fabricated ML/RAG
          outputs are displayed prior to implementation.
        </span>
      </div>

      <h4 style={{ margin: "0 0 0.5rem", fontSize: "0.92rem" }}>Planned Capabilities</h4>
      <ul style={{ margin: 0, paddingLeft: "1.2rem", color: "#334155", lineHeight: 1.7 }}>
        {plannedFeatures.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </div>
  );
}
