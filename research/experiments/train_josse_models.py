"""Reproducible Phase 4 ML & SHAP experiment script on the JOSSE Jira dataset.

Enforces:
- Prediction-time feature filtering (excludes post-creation/leaking columns)
- Issue-key and content deduplication
- Strict chronological Train (70%) / Validation (15%) / Test (15%) splits
- Validation-based hyperparameter & model selection (Logistic Regression, Random Forest, XGBoost)
- Unbiased Test evaluation (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix)
- SHAP global & local explainability + publication charts
"""

from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.ml.features import (  # noqa: E402
    FEATURE_LABELS,
    FEATURE_NAMES,
    JIRA_PRIORITY_MAP,
    RISK_THRESHOLDS,
    build_feature_dict,
)

RANDOM_STATE = 42
csv.field_size_limit(10_000_000)

EXCLUDED_LEAKING_COLUMNS = [
    "Time Spent",
    "Σ Time Spent",
    "Remaining Estimate",
    "Work Ratio",
    "Resolved",
    "Updated",
    "Last Viewed",
    "Resolution",
    "Status",
    "Log Work",
    "Comment",
    "Fix Version/s",
    "Votes",
    "Attachment",
    "Custom field (Days since last comment)",
    "Custom field (First Response Date)",
    "Custom field (Last commented by a User)",
    "Custom field (Last updater)",
    "Custom field (Actual Story Points)",
    "Custom field (Pull Request URL)",
]


def _read_raw_jira_csv(path: Path) -> list[dict[str, Any]]:
    """Read a raw Jira CSV preserving repeated multi-column values (e.g. Depend links)."""
    rows_out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        cleaned_lines = (line.replace("\0", "") for line in f)
        reader = csv.reader(cleaned_lines, quotechar='"', delimiter=",", quoting=csv.QUOTE_ALL)
        try:
            header = next(reader)
        except StopIteration:
            return []

        depend_indices = [
            idx
            for idx, col in enumerate(header)
            if col.strip().lower()
            in {
                "outward issue link (depend)",
                "outward issue link (depends)",
                "outward issue link (dependency)",
                "outward issue link (dependent)",
                "outward issue link (blocker)",
                "outward issue link (blocked)",
                "outward issue link (required)",
                "outward issue link (sequence)",
            }
        ]
        col_first_idx: dict[str, int] = {}
        for idx, col in enumerate(header):
            if col not in col_first_idx:
                col_first_idx[col] = idx

        def _get(row: list[str], col: str) -> str:
            idx = col_first_idx.get(col)
            if idx is None or idx >= len(row):
                return ""
            return row[idx].strip()

        ecosystem = "Spring" if "Spring" in path.name else ("JBoss" if "JBoss" in path.name else "Apache_ASF")

        for raw in reader:
            if not raw:
                continue
            dep_count = sum(1 for i in depend_indices if i < len(raw) and raw[i].strip() != "")
            rows_out.append(
                {
                    "source_file": path.name,
                    "ecosystem": ecosystem,
                    "issue_key": _get(raw, "Issue key"),
                    "project_key": _get(raw, "Project key"),
                    "issue_type": _get(raw, "Issue Type"),
                    "priority": _get(raw, "Priority"),
                    "assignee": _get(raw, "Assignee"),
                    "summary": _get(raw, "Summary"),
                    "description": _get(raw, "Description"),
                    "created_raw": _get(raw, "Created"),
                    "due_date_raw": _get(raw, "Due Date"),
                    "original_estimate_raw": _get(raw, "Original Estimate"),
                    "time_spent_raw": _get(raw, "Time Spent"),
                    "dependency_count": dep_count,
                }
            )
    return rows_out


def load_and_audit_josse(data_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load JOSSE CSVs, audit missingness/duplicates, and return clean labeled records."""
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}. Run download_josse.py first.")

    all_rows: list[dict[str, Any]] = []
    for file_path in csv_files:
        all_rows.extend(_read_raw_jira_csv(file_path))

    raw_df = pd.DataFrame(all_rows)
    raw_total = len(raw_df)

    raw_df["original_estimate_sec"] = pd.to_numeric(raw_df["original_estimate_raw"], errors="coerce")
    raw_df["time_spent_sec"] = pd.to_numeric(raw_df["time_spent_raw"], errors="coerce")
    raw_df["created_dt"] = pd.to_datetime(raw_df["created_raw"], format="mixed", errors="coerce", utc=True)

    missing_audit = {
        "raw_total_rows": int(raw_total),
        "missing_due_date_rows": int((raw_df["due_date_raw"] == "").sum()),
        "missing_original_estimate_rows": int(raw_df["original_estimate_sec"].isna().sum()),
        "non_positive_original_estimate_rows": int((raw_df["original_estimate_sec"] <= 0).sum()),
        "missing_time_spent_rows": int(raw_df["time_spent_sec"].isna().sum()),
        "missing_created_dt_rows": int(raw_df["created_dt"].isna().sum()),
        "missing_priority_rows": int((raw_df["priority"] == "").sum()),
        "missing_assignee_rows": int((raw_df["assignee"] == "").sum()),
        "missing_description_rows": int((raw_df["description"] == "").sum()),
    }

    labeled = raw_df[
        (raw_df["original_estimate_sec"] > 0)
        & (raw_df["time_spent_sec"] >= 0)
        & (raw_df["created_dt"].notna())
        & (raw_df["issue_key"] != "")
    ].copy()

    before_dedup = len(labeled)
    labeled = labeled.sort_values("created_dt", ascending=True)
    dup_issue_keys = int(labeled.duplicated(subset=["issue_key"]).sum())
    labeled = labeled.drop_duplicates(subset=["issue_key"], keep="first")

    labeled["content_fp"] = (
        labeled["summary"].str.lower().str.strip()
        + "||"
        + labeled["original_estimate_sec"].astype(str)
        + "||"
        + labeled["created_raw"].astype(str)
    )
    dup_content = int(labeled.duplicated(subset=["content_fp"]).sum())
    labeled = labeled.drop_duplicates(subset=["content_fp"], keep="first").drop(columns=["content_fp"])
    labeled = labeled.sort_values("created_dt", ascending=True).reset_index(drop=True)

    # Target: Effort Overrun (Time Spent > Original Estimate)
    labeled["is_effort_overrun"] = (
        labeled["time_spent_sec"] > labeled["original_estimate_sec"]
    ).astype(int)

    feature_rows = []
    for row in labeled.itertuples(index=False):
        prio_norm = JIRA_PRIORITY_MAP.get(str(row.priority).lower().strip(), 2)
        feat = build_feature_dict(
            planned_hours=float(row.original_estimate_sec) / 3600.0,
            priority_level=prio_norm,
            dependency_count=int(row.dependency_count),
            title=str(row.summary),
            description=str(row.description),
            has_assignee=bool(str(row.assignee).strip()),
            created_dayofweek=int(row.created_dt.weekday()),
            created_month=int(row.created_dt.month),
        )
        feature_rows.append(feat)

    features_df = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
    dataset_df = pd.concat(
        [
            labeled[["issue_key", "ecosystem", "project_key", "created_dt", "is_effort_overrun"]],
            features_df,
        ],
        axis=1,
    )

    pos_count = int(dataset_df["is_effort_overrun"].sum())
    neg_count = int(len(dataset_df) - pos_count)

    audit = {
        **missing_audit,
        "labeled_before_dedup": int(before_dedup),
        "duplicate_issue_keys_removed": dup_issue_keys,
        "duplicate_content_removed": dup_content,
        "final_clean_rows": int(len(dataset_df)),
        "class_distribution": {
            "0_within_estimate": neg_count,
            "1_effort_overrun": pos_count,
            "overrun_rate": round(pos_count / len(dataset_df), 4),
        },
        "ecosystem_breakdown": {
            eco: {
                "count": int(len(grp)),
                "overrun_rate": round(float(grp["is_effort_overrun"].mean()), 4),
            }
            for eco, grp in dataset_df.groupby("ecosystem")
        },
        "date_range_utc": {
            "min_created": dataset_df["created_dt"].min().isoformat(),
            "max_created": dataset_df["created_dt"].max().isoformat(),
        },
        "excluded_leaking_columns": EXCLUDED_LEAKING_COLUMNS,
        "prediction_time_features": FEATURE_NAMES,
    }
    return dataset_df, audit


def chronological_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split strictly by Created timestamp (70% train, 15% val, 15% test)."""
    df_sorted = df.sort_values("created_dt", ascending=True).reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(0.70 * n)
    val_end = int(0.85 * n)

    train_df = df_sorted.iloc[:train_end].copy()
    val_df = df_sorted.iloc[train_end:val_end].copy()
    test_df = df_sorted.iloc[val_end:].copy()

    # Strict anti-leakage assertions
    assert train_df["created_dt"].max() <= val_df["created_dt"].min()
    assert val_df["created_dt"].max() <= test_df["created_dt"].min()
    assert set(train_df["issue_key"]).isdisjoint(set(val_df["issue_key"]))
    assert set(train_df["issue_key"]).isdisjoint(set(test_df["issue_key"]))
    assert set(val_df["issue_key"]).isdisjoint(set(test_df["issue_key"]))
    return train_df, val_df, test_df


def _find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select probability threshold on Validation split maximizing F1-score."""
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.70, 51):
        score = float(f1_score(y_true, (y_prob >= thresh).astype(int), zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 2)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute classification, ranking, and confusion matrix metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": cm,
    }


def _tune_and_evaluate(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Pipeline], str]:
    """Train Logistic Regression, Random Forest, and XGBoost; select best by Validation ROC-AUC."""
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    pos_weight = round(neg / max(1, pos), 3)

    candidates: dict[str, list[tuple[dict[str, Any], Pipeline]]] = {
        "LogisticRegression": [],
        "RandomForest": [],
        "XGBoost": [],
    }

    for c_val in (0.05, 0.25, 1.0, 5.0):
        for cw in (None, "balanced"):
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=c_val,
                            class_weight=cw,
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            )
            candidates["LogisticRegression"].append(({"C": c_val, "class_weight": cw}, pipe))

    for n_est in (200, 400):
        for depth in (6, 10, None):
            for leaf in (3, 8):
                for cw in (None, "balanced_subsample"):
                    pipe = Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            (
                                "clf",
                                RandomForestClassifier(
                                    n_estimators=n_est,
                                    max_depth=depth,
                                    min_samples_leaf=leaf,
                                    class_weight=cw,
                                    n_jobs=2,
                                    random_state=RANDOM_STATE,
                                ),
                            ),
                        ]
                    )
                    candidates["RandomForest"].append(
                        (
                            {
                                "n_estimators": n_est,
                                "max_depth": depth,
                                "min_samples_leaf": leaf,
                                "class_weight": cw,
                            },
                            pipe,
                        )
                    )

    for n_est in (150, 300):
        for depth in (3, 5, 6):
            for lr in (0.03, 0.08):
                for spw in (1.0, pos_weight):
                    pipe = Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            (
                                "clf",
                                xgb.XGBClassifier(
                                    n_estimators=n_est,
                                    max_depth=depth,
                                    learning_rate=lr,
                                    subsample=0.85,
                                    colsample_bytree=0.85,
                                    scale_pos_weight=spw,
                                    eval_metric="logloss",
                                    n_jobs=2,
                                    random_state=RANDOM_STATE,
                                ),
                            ),
                        ]
                    )
                    candidates["XGBoost"].append(
                        (
                            {
                                "n_estimators": n_est,
                                "max_depth": depth,
                                "learning_rate": lr,
                                "scale_pos_weight": spw,
                            },
                            pipe,
                        )
                    )

    results: dict[str, Any] = {}
    best_pipelines: dict[str, Pipeline] = {}

    for model_name, configs in candidates.items():
        best_score = (-1.0, -1.0)
        best_entry = None
        best_pipe = None

        for params, pipe in configs:
            pipe.fit(X_train, y_train)
            val_prob = pipe.predict_proba(X_val)[:, 1]
            val_thresh = _find_best_threshold(y_val, val_prob)
            val_metrics = evaluate_predictions(y_val, val_prob, threshold=val_thresh)
            key_score = (val_metrics["pr_auc"], val_metrics["roc_auc"])
            if key_score > best_score:
                best_score = key_score
                test_prob = pipe.predict_proba(X_test)[:, 1]
                test_metrics = evaluate_predictions(y_test, test_prob, threshold=val_thresh)
                best_entry = {
                    "best_params": params,
                    "validation": val_metrics,
                    "test": test_metrics,
                }
                best_pipe = pipe

        assert best_entry is not None and best_pipe is not None
        results[model_name] = best_entry
        best_pipelines[model_name] = best_pipe
        print(
            f"[{model_name}] Val PR-AUC={best_entry['validation']['pr_auc']:.4f}, "
            f"ROC-AUC={best_entry['validation']['roc_auc']:.4f}, F1={best_entry['validation']['f1_score']:.4f} | "
            f"Test PR-AUC={best_entry['test']['pr_auc']:.4f}, ROC-AUC={best_entry['test']['roc_auc']:.4f}, "
            f"F1={best_entry['test']['f1_score']:.4f}"
        )

    winner_name = max(
        results.keys(),
        key=lambda m: (results[m]["validation"]["pr_auc"], results[m]["validation"]["roc_auc"]),
    )
    return results, best_pipelines, winner_name


def _compute_shap_and_plots(
    winner_name: str,
    winner_pipe: Pipeline,
    best_pipelines: dict[str, Pipeline],
    results: dict[str, Any],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    artifacts_dir: Path,
) -> list[dict[str, Any]]:
    """Generate ROC/PR/Confusion Matrix/SHAP plots and return global SHAP importance."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrices (3-panel on Test set)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (name, res) in zip(axes, results.items()):
        cm = np.array(res["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name}\n(Test F1={res['test']['f1_score']:.3f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1], ["Within Est.", "Overrun"])
        ax.set_yticks([0, 1], ["Within Est.", "Overrun"])
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=11,
                    fontweight="bold",
                )
    plt.tight_layout()
    fig.savefig(artifacts_dir / "confusion_matrices.png", dpi=180)
    plt.close(fig)

    # 2. ROC Curves Comparison (Test set)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for name, pipe in best_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = results[name]["test"]["roc_auc"]
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison (Chronological Test Split)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(artifacts_dir / "roc_curves.png", dpi=180)
    plt.close(fig)

    # 3. Precision-Recall Curves Comparison (Test set)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    baseline_rate = float(y_test.mean())
    for name, pipe in best_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_val = results[name]["test"]["pr_auc"]
        ax.plot(rec, prec, lw=2, label=f"{name} (PR-AUC = {pr_val:.4f})")
    ax.axhline(baseline_rate, linestyle="--", color="gray", lw=1, label=f"Prevalence ({baseline_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve Comparison (Chronological Test Split)")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(artifacts_dir / "pr_curves.png", dpi=180)
    plt.close(fig)

    # 4. SHAP Global & Local Explanations for Winning Model
    imputer = winner_pipe.named_steps["imputer"]
    clf = winner_pipe.named_steps["clf"]
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=FEATURE_NAMES)

    if winner_name == "LogisticRegression":
        scaler = winner_pipe.named_steps["scaler"]
        X_train_scaled = scaler.transform(imputer.transform(X_train))
        X_test_scaled = scaler.transform(X_test_imp)
        explainer = shap.LinearExplainer(clf, X_train_scaled)
        shap_vals = np.asarray(explainer.shap_values(X_test_scaled))
        X_display = X_test_imp
    else:
        explainer = shap.TreeExplainer(clf)
        raw_sv = explainer.shap_values(X_test_imp)
        arr = np.asarray(raw_sv)
        if arr.ndim == 3:
            shap_vals = arr[:, :, 1]
        else:
            shap_vals = arr
        X_display = X_test_imp

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    global_importance = sorted(
        [
            {
                "feature": fname,
                "label": FEATURE_LABELS[fname],
                "mean_abs_shap": round(float(val), 5),
            }
            for fname, val in zip(FEATURE_NAMES, mean_abs_shap)
        ],
        key=lambda item: item["mean_abs_shap"],
        reverse=True,
    )

    # Global bar chart
    top_items = list(reversed(global_importance))
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.barh([it["label"] for it in top_items], [it["mean_abs_shap"] for it in top_items], color="#2563eb")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Effort Overrun Log-Odds)")
    ax.set_title(f"Global Feature Importance ({winner_name} via SHAP)")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(artifacts_dir / "shap_global_importance.png", dpi=180)
    plt.close(fig)

    # SHAP beeswarm plot
    plt.figure(figsize=(8.0, 5.2))
    shap.summary_plot(
        shap_vals,
        X_display.rename(columns=FEATURE_LABELS),
        show=False,
        max_display=12,
    )
    plt.title(f"SHAP Summary Plot ({winner_name} on Test Split)")
    plt.tight_layout()
    plt.savefig(artifacts_dir / "shap_beeswarm.png", dpi=180)
    plt.close()

    # Local example (highest-risk test task)
    test_probs = winner_pipe.predict_proba(X_test)[:, 1]
    top_idx = int(np.argmax(test_probs))
    local_sv = shap_vals[top_idx]
    order = np.argsort(np.abs(local_sv))
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    colors = ["#dc2626" if local_sv[i] > 0 else "#16a34a" for i in order]
    ax.barh([FEATURE_LABELS[FEATURE_NAMES[i]] for i in order], [local_sv[i] for i in order], color=colors)
    ax.axvline(0, color="#0f172a", lw=0.9)
    ax.set_xlabel("SHAP Contribution (Red = Increases Overrun Risk, Green = Decreases)")
    ax.set_title(f"Local SHAP Explanation (Test Sample #{top_idx}, P={test_probs[top_idx]:.3f})")
    plt.tight_layout()
    fig.savefig(artifacts_dir / "shap_local_example.png", dpi=180)
    plt.close(fig)

    return global_importance


def run_experiment() -> dict[str, Any]:
    """Run full Phase 4 reproducible training, evaluation, and artifact export."""
    data_dir = ROOT_DIR / "research" / "data" / "external" / "josse"
    eval_dir = ROOT_DIR / "research" / "evaluation"
    paper_dir = ROOT_DIR / "research" / "paper_artifacts"
    bundle_path = ROOT_DIR / "backend" / "ml_artifacts" / "effort_overrun_bundle.joblib"
    eval_dir.mkdir(parents=True, exist_ok=True)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    df, audit = load_and_audit_josse(data_dir)
    train_df, val_df, test_df = chronological_split(df)

    X_train, y_train = train_df[FEATURE_NAMES], train_df["is_effort_overrun"].to_numpy()
    X_val, y_val = val_df[FEATURE_NAMES], val_df["is_effort_overrun"].to_numpy()
    X_test, y_test = test_df[FEATURE_NAMES], test_df["is_effort_overrun"].to_numpy()

    results, best_pipelines, winner_name = _tune_and_evaluate(
        X_train, y_train, X_val, y_val, X_test, y_test
    )
    winner_pipe = best_pipelines[winner_name]

    global_shap = _compute_shap_and_plots(
        winner_name,
        winner_pipe,
        best_pipelines,
        results,
        X_train,
        X_test,
        y_test,
        paper_dir,
    )

    splits_summary = {
        "strategy": "Chronological split ordered by Jira issue Created UTC timestamp",
        "train": {
            "rows": int(len(train_df)),
            "overrun_rate": round(float(y_train.mean()), 4),
            "min_created": train_df["created_dt"].min().isoformat(),
            "max_created": train_df["created_dt"].max().isoformat(),
        },
        "validation": {
            "rows": int(len(val_df)),
            "overrun_rate": round(float(y_val.mean()), 4),
            "min_created": val_df["created_dt"].min().isoformat(),
            "max_created": val_df["created_dt"].max().isoformat(),
        },
        "test": {
            "rows": int(len(test_df)),
            "overrun_rate": round(float(y_test.mean()), 4),
            "min_created": test_df["created_dt"].min().isoformat(),
            "max_created": test_df["created_dt"].max().isoformat(),
        },
    }

    report = {
        "experiment": "Phase 4: Jira Task Effort Overrun Prediction & SHAP Explainability",
        "dataset": "JOSSE Raw Jira CSVs (Spring, JBoss, Apache ASF)",
        "target_definition": "is_effort_overrun = 1 if Time Spent > Original Estimate else 0",
        "random_state": RANDOM_STATE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit": audit,
        "splits": splits_summary,
        "selection_criterion": "Validation PR-AUC (tie-breaker: Validation ROC-AUC; threshold tuned on Validation F1)",
        "selected_model": winner_name,
        "risk_thresholds": RISK_THRESHOLDS,
        "models": results,
        "global_shap_importance": global_shap,
    }

    (eval_dir / "phase4_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Background sample for LinearExplainer fallback if LR ever wins
    bg_imputed = winner_pipe.named_steps["imputer"].transform(X_train.iloc[:150])
    bundle = {
        "model_name": winner_name,
        "pipeline": winner_pipe,
        "feature_names": FEATURE_NAMES,
        "feature_labels": FEATURE_LABELS,
        "risk_thresholds": RISK_THRESHOLDS,
        "global_shap_importance": global_shap,
        "shap_background_imputed": bg_imputed,
        "selected_metrics": results[winner_name],
        "all_model_metrics": results,
        "dataset_summary": {
            "dataset": "JOSSE Raw Jira CSVs",
            "final_clean_rows": audit["final_clean_rows"],
            "overrun_rate": audit["class_distribution"]["overrun_rate"],
            "splits": splits_summary,
        },
        "trained_at_utc": report["generated_at_utc"],
    }
    joblib.dump(bundle, bundle_path)
    print(f"Selected winning model: {winner_name}")
    print(f"Saved model bundle to {bundle_path}")
    print(f"Saved evaluation report to {eval_dir / 'phase4_metrics.json'}")
    return report


if __name__ == "__main__":
    run_experiment()
