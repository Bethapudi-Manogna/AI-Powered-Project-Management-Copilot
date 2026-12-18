"""Generate publication-quality comparative charts for Phase 9 evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IN_JSON = ROOT / "research" / "evaluation" / "phase9_comparative_eval.json"
OUT_PNG = ROOT / "research" / "paper_artifacts" / "phase9_comparative_bars.png"


def main() -> None:
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))
    t3 = data["table3_head_to_head"]
    f28 = data["full_28_summary"]
    nb = data["baseline_paper"]["notebook_audit"]

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel (a): Published Table 3 Head-to-Head (n=7)
    ax = axes[0]
    metrics_a = ["Count\nCosine", "TF-IDF\nCosine", "MiniLM\nSemantic", "Key-Fact\nRecall", "Strict\nCorrect"]
    alam_vals = [
        t3["alam_table3"]["count_cosine"] * 100,
        t3["alam_table3"]["tfidf_cosine"] * 100,
        t3["alam_table3"]["minilm_semantic"] * 100,
        t3["alam_table3"]["fact_recall"] * 100,
        t3["alam_table3"]["strict_fact_correct_rate"] * 100,
    ]
    ours_raw = [
        t3["our_hybrid_rag_raw"]["count_cosine"] * 100,
        t3["our_hybrid_rag_raw"]["tfidf_cosine"] * 100,
        t3["our_hybrid_rag_raw"]["minilm_semantic"] * 100,
        t3["our_hybrid_rag_raw"]["fact_recall"] * 100,
        t3["our_hybrid_rag_raw"]["strict_fact_correct_rate"] * 100,
    ]
    ours_clean = [
        t3["our_hybrid_rag_clean"]["count_cosine"] * 100,
        t3["our_hybrid_rag_clean"]["tfidf_cosine"] * 100,
        t3["our_hybrid_rag_clean"]["minilm_semantic"] * 100,
        t3["our_hybrid_rag_raw"]["fact_recall"] * 100,
        t3["our_hybrid_rag_raw"]["strict_fact_correct_rate"] * 100,
    ]

    x = np.arange(len(metrics_a))
    w = 0.26
    b1 = ax.bar(x - w, alam_vals, w, label="Alam et al. (SFT-1 12B)", color="#94a3b8", edgecolor="#334155", linewidth=0.6)
    b2 = ax.bar(x, ours_raw, w, label="Ours (Raw + Citations)", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.6)
    b3 = ax.bar(x + w, ours_clean, w, label="Ours (Citation-Stripped)", color="#10b981", edgecolor="#065f46", linewidth=0.6)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 1.2), ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_a)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("(a) Published Table 3 Head-to-Head (n=7)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (b): Headline n=28 Deconstruction & Our Expanded n=28 Set
    ax = axes[1]
    groups_b = [
        "Alam Reported\nMean (n=28)*",
        "Alam NB Open\nSubset (n=9)",
        "Alam NB Near-\nExact (n=19)",
        "Ours Expanded\nRaw (n=28)",
        "Ours Expanded\nClean (n=28)",
    ]
    cos_b = [
        nb["reported_paper_cosine"] * 100,
        nb["subset_open_ended_9_cosine_mean"] * 100,
        nb["subset_near_exact_19_cosine_mean"] * 100,
        f28["our_raw"]["count_cosine"] * 100,
        f28["our_clean"]["count_cosine"] * 100,
    ]
    sem_b = [
        nb["reported_paper_semantic"] * 100,
        nb["subset_open_ended_9_semantic_mean"] * 100,
        nb["subset_near_exact_19_semantic_mean"] * 100,
        f28["our_raw"]["minilm_semantic"] * 100,
        f28["our_clean"]["minilm_semantic"] * 100,
    ]
    xb = np.arange(len(groups_b))
    wb = 0.35
    bb1 = ax.bar(xb - wb / 2, cos_b, wb, label="CountVectorizer Cosine (%)", color="#0284c7", edgecolor="#0c4a6e", linewidth=0.6)
    bb2 = ax.bar(xb + wb / 2, sem_b, wb, label="Semantic Sim. (% †)", color="#f59e0b", edgecolor="#78350f", linewidth=0.6)
    for bars in (bb1, bb2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 1.2), ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xb)
    ax.set_xticklabels(groups_b, fontsize=7.8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("(b) Baseline n=28 Deconstruction vs. Ours (n=28)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (c): RAG Faithfulness, Citation Accuracy & Response Latency
    ax = axes[2]
    rq = f28["rag_quality"]
    qual_labels = ["Gold Page\nRecall@5", "Citation\nAccuracy", "Key-Fact\nRecall", "Strict\nCorrect", "Grounded\nRate"]
    qual_vals = [
        rq["gold_page_recall_at_5"] * 100,
        rq["strict_citation_accuracy"] * 100,
        rq["fact_recall_mean"] * 100,
        rq["strict_fact_correct_rate"] * 100,
        rq["grounded_rate"] * 100,
    ]
    colors_c = ["#0d9488", "#0284c7", "#2563eb", "#4f46e5", "#7c3aed"]
    xc = np.arange(len(qual_labels))
    bc = ax.bar(xc, qual_vals, 0.56, color=colors_c, edgecolor="#1e293b", linewidth=0.6)
    for bar in bc:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.4), ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(qual_labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Quality Rate (%)")
    ax.set_title("(c) Hybrid RAG Quality on EkhushBD (n=28)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.text(
        0.5,
        0.10,
        f"Mean Latency: {rq['total_latency_sec_mean']:.2f}s (292ms ret. + 1.29s LLM)\nvs. Alam et al. Table 2: {t3['alam_table3']['reported_latency_sec_mean']:.2f}s (3.07x faster on Table 3)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    fig.suptitle(
        "Phase 9 Comparative Evaluation: Hybrid RAG + Gemini vs. Alam et al. (IEEE Access 2025, EkhushBD Corpus)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "*Alam et al. private Analysis.csv (n=28) is absent from repo; Panel (b) compares against published notebook diagonal vectors (n=9 + n=19). †Alam n=28 used USE-v4; all Table 3 & Our n=28 scores use ONNX all-MiniLM-L6-v2.",
        ha="center",
        fontsize=7.8,
        color="#475569",
    )
    plt.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved chart -> {OUT_PNG}")


if __name__ == "__main__":
    main()
