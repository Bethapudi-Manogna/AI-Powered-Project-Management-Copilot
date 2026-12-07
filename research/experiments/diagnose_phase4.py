"""Diagnostic analysis of Phase 4 JOSSE dataset (Train & Validation splits only)."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR / "research" / "experiments"))

from app.ml.features import FEATURE_NAMES  # noqa: E402
from train_josse_models import chronological_split, load_and_audit_josse  # noqa: E402


def run_diagnostic() -> dict:
    data_dir = ROOT_DIR / "research" / "data" / "external" / "josse"
    df, audit = load_and_audit_josse(data_dir)
    train_df, val_df, test_df = chronological_split(df)

    report = {
        "ecosystem_by_split": {},
        "feature_shift_train_vs_val": {},
        "target_rate_by_ecosystem_in_train_val": {},
        "planned_hours_quantiles": {},
    }

    for split_name, sdf in [("train", train_df), ("validation", val_df), ("test_metadata_only", test_df)]:
        eco_counts = sdf["ecosystem"].value_counts().to_dict()
        eco_pct = {k: round(v / len(sdf), 4) for k, v in eco_counts.items()}
        report["ecosystem_by_split"][split_name] = {
            "rows": int(len(sdf)),
            "ecosystem_counts": eco_counts,
            "ecosystem_share": eco_pct,
        }

    # Inspect feature & target behavior strictly on Train + Val
    for eco, grp in pd.concat([train_df, val_df]).groupby("ecosystem"):
        report["target_rate_by_ecosystem_in_train_val"][eco] = {
            "rows": int(len(grp)),
            "overrun_rate": round(float(grp["is_effort_overrun"].mean()), 4),
            "median_planned_hours": round(float(grp["planned_hours"].median()), 2),
        }

    for col in FEATURE_NAMES:
        tr_mean = float(train_df[col].mean())
        va_mean = float(val_df[col].mean())
        tr_std = float(train_df[col].std() or 1.0)
        smd = (va_mean - tr_mean) / tr_std
        report["feature_shift_train_vs_val"][col] = {
            "train_mean": round(tr_mean, 4),
            "val_mean": round(va_mean, 4),
            "std_mean_diff": round(smd, 4),
            "train_corr_target": round(float(train_df[col].corr(train_df["is_effort_overrun"])), 4),
        }

    for split_name, sdf in [("train", train_df), ("validation", val_df)]:
        report["planned_hours_quantiles"][split_name] = {
            "q25": round(float(sdf["planned_hours"].quantile(0.25)), 2),
            "q50": round(float(sdf["planned_hours"].quantile(0.50)), 2),
            "q75": round(float(sdf["planned_hours"].quantile(0.75)), 2),
            "q95": round(float(sdf["planned_hours"].quantile(0.95)), 2),
        }

    out_path = ROOT_DIR / "research" / "evaluation" / "phase4_diagnostic.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_diagnostic()
