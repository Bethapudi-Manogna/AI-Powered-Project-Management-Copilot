"""Generate publication figure for Phase 7 External Dataset Mutability & Censoring Audit."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
audit_path = ROOT_DIR / "research" / "evaluation" / "phase7_external_audit.json"
out_path = ROOT_DIR / "research" / "paper_artifacts" / "phase7_external_audit.png"

audit = json.loads(audit_path.read_text(encoding="utf-8"))
mut = audit["post_creation_mutability_changelog"]["mutations_by_field"]
sens = audit["frozen_model_sensitivity"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

# Panel 1: Post-creation mutation rates across 560 Apache Jira issues
fields = list(mut.keys())
labels_map = {
    "assignee": "Assignee",
    "description": "Description",
    "timeoriginalestimate": "Original Estimate",
    "link": "Issue Links",
    "summary": "Summary",
    "priority": "Priority",
    "issuetype": "Issue Type",
}
y_labels = [labels_map.get(f, f) for f in fields][::-1]
rates = [mut[f]["rate"] * 100.0 for f in fields][::-1]
colors = ["#d9534f" if f == "timeoriginalestimate" else "#3b7ddd" for f in fields][::-1]

bars = ax1.barh(y_labels, rates, color=colors, edgecolor="#222", linewidth=0.5)
ax1.set_xlabel("% of Issues Modified After Creation (n = 560)")
ax1.set_title("Post-Creation Mutability via Live Jira Changelogs")
ax1.set_xlim(0, 72)
for b, r in zip(bars, rates):
    ax1.text(b.get_width() + 1.0, b.get_y() + b.get_height() / 2, f"{r:.1f}%", va="center", fontsize=9)
ax1.grid(axis="x", linestyle="--", alpha=0.4)

# Panel 2: Sensitivity across Full (n=560) -> Resolved (n=473) -> Unmodified Estimate (n=366)
cohorts = ["Full\n(n=560)", "Resolved >0h\n(n=473)", "Resolved + Unmod Est\n(n=366)"]
cohort_keys = ["full_n560", "resolved_and_timespent_gt0", "resolved_timespent_gt0_and_unmodified_estimate"]
x = np.arange(len(cohorts))
w = 0.25

for i, (mname, col) in enumerate([("LogisticRegression", "#1f77b4"), ("RandomForest", "#2ca02c"), ("XGBoost", "#ff7f0e")]):
    vals = [sens[ck][mname]["roc_auc"] for ck in cohort_keys]
    rects = ax2.bar(x + (i - 1) * w, vals, width=w, label=mname, color=col, edgecolor="#222", linewidth=0.5)
    for rect, v in zip(rects, vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

ax2.set_xticks(x)
ax2.set_xticklabels(cohorts)
ax2.set_ylim(0.50, 0.86)
ax2.set_ylabel("Frozen External ROC-AUC")
ax2.set_title("Censoring & Estimate-Mutability Sensitivity")
ax2.legend(loc="upper left", fontsize=8.5)
ax2.grid(axis="y", linestyle="--", alpha=0.4)

fig.tight_layout()
fig.savefig(out_path, dpi=220)
print(f"Saved {out_path}")
