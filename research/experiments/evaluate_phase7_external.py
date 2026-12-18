"""Phase 7 Independent External Evaluation & ML Feature Ablation Study.

Freezes all v2 preprocessing pipelines, hyperparameters, calibration methods,
and thresholds derived on JOSSE Train/Validation, then evaluates ONCE on the
unseen post-2020 Apache ASF Jira cohort (zero tuning on external data).
"""

from datetime import datetime, timezone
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
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score, average_precision_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR / "research" / "experiments"))

from app.ml.features import (  # noqa: E402
    FEATURE_LABELS,
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    JIRA_PRIORITY_MAP,
    build_v2_feature_dict,
)
from train_josse_v2 import (  # noqa: E402
    build_feature_frame,
    compute_causal_historical_features,
    compute_oof_tfidf_feature,
    evaluate_full,
    load_clean_josse_with_resolved,
)

RANDOM_STATE = 42

NLP_ONLY_ADDED = [
    "nlp_uncertainty_count",
    "nlp_has_code_trace",
    "nlp_question_count",
    "nlp_tfidf_risk_score",
]
HIST_ONLY_ADDED = [
    "hist_proj_open_load_30d",
    "hist_assignee_open_load_30d",
    "hist_proj_resolved_overrun_rate",
    "hist_assignee_resolved_overrun_rate",
    "planned_hours_vs_proj_ratio",
    "hist_proj_prior_count_log",
]


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> float:
    """Compute Expected Calibration Error (ECE) over quantile/uniform bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b0) & (y_prob < b1 if b1 < 1.0 else y_prob <= b1)
        if np.any(mask):
            acc_bin = float(y_true[mask].mean())
            conf_bin = float(y_prob[mask].mean())
            ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return round(float(ece), 4)


def load_external_apache_df(json_path: Path, josse_keys: set[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    records = json.loads(json_path.read_text(encoding="utf-8"))
    df = pd.DataFrame(records)
    df["original_estimate_sec"] = pd.to_numeric(df["original_estimate_sec"], errors="coerce")
    df["time_spent_sec"] = pd.to_numeric(df["time_spent_sec"], errors="coerce")
    df["created_dt"] = pd.to_datetime(df["created_raw"], format="mixed", errors="coerce", utc=True)
    df["resolved_dt"] = pd.to_datetime(df["resolved_raw"], format="mixed", errors="coerce", utc=True)

    missing_audit = {
        "raw_records": int(len(df)),
        "missing_due_date_rows": int((df["due_date_raw"].fillna("") == "").sum()),
        "missing_priority_rows": int((df["priority"].fillna("") == "").sum()),
        "missing_assignee_rows": int((df["assignee"].fillna("") == "").sum()),
        "missing_description_rows": int((df["description"].fillna("") == "").sum()),
        "missing_resolved_rows": int(df["resolved_dt"].isna().sum()),
    }

    clean = df[
        (df["original_estimate_sec"] > 0)
        & (df["time_spent_sec"] >= 0)
        & (df["created_dt"].notna())
        & (df["issue_key"] != "")
    ].copy()
    clean = clean.sort_values("created_dt", ascending=True).drop_duplicates("issue_key", keep="first").reset_index(drop=True)

    # Assert strict non-overlap with JOSSE
    assert set(clean["issue_key"]).isdisjoint(josse_keys), "External dataset overlaps with JOSSE!"

    clean["ecosystem"] = "Apache_ASF_External"
    clean["is_effort_overrun"] = (clean["time_spent_sec"] > clean["original_estimate_sec"]).astype(int)
    clean["planned_hours"] = clean["original_estimate_sec"] / 3600.0

    audit = {
        **missing_audit,
        "clean_disjoint_rows": int(len(clean)),
        "unique_projects": int(clean["project_key"].nunique()),
        "top_projects": clean["project_key"].value_counts().head(8).to_dict(),
        "date_range_utc": {
            "min_created": clean["created_dt"].min().isoformat(),
            "max_created": clean["created_dt"].max().isoformat(),
        },
        "class_distribution": {
            "0_within_estimate": int((clean["is_effort_overrun"] == 0).sum()),
            "1_effort_overrun": int((clean["is_effort_overrun"] == 1).sum()),
            "overrun_rate": round(float(clean["is_effort_overrun"].mean()), 4),
        },
        "zero_overlap_with_josse_verified": True,
    }
    return clean, audit


def _fit_frozen_family_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    v2_report: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Pipeline]]:
    """Refit exact frozen v2 configurations strictly on JOSSE Train (no external tuning)."""
    lr_params = v2_report["models"]["LogisticRegression"]["best_params"]
    rf_params = v2_report["models"]["RandomForest"]["best_params"]
    xgb_params = v2_report["models"]["XGBoost"]["best_params"]

    lr_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**lr_params, max_iter=1500, random_state=RANDOM_STATE)),
        ]
    ).fit(X_train, y_train)

    rf_base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(**rf_params, n_jobs=2, random_state=RANDOM_STATE)),
        ]
    ).fit(X_train, y_train)
    rf_cal = CalibratedClassifierCV(rf_base, method="isotonic", cv=5).fit(X_train, y_train)

    xgb_base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                xgb.XGBClassifier(
                    **xgb_params,
                    subsample=0.85,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    n_jobs=2,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ).fit(X_train, y_train)
    xgb_cal = CalibratedClassifierCV(xgb_base, method="isotonic", cv=5).fit(X_train, y_train)

    return (
        {"LogisticRegression": lr_pipe, "RandomForest": rf_cal, "XGBoost": xgb_cal},
        {"LogisticRegression": lr_pipe, "RandomForest": rf_base, "XGBoost": xgb_base},
    )


def run_ablation_study(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_ext: pd.DataFrame,
    y_ext: np.ndarray,
    v2_report: dict[str, Any],
) -> dict[str, Any]:
    """Measure incremental contribution of Metadata, +NLP, +Historical, and Full v2 features."""
    feature_groups = {
        "1_Metadata_Only": FEATURE_NAMES,
        "2_Metadata_Plus_NLP": FEATURE_NAMES + NLP_ONLY_ADDED,
        "3_Metadata_Plus_History": FEATURE_NAMES + HIST_ONLY_ADDED,
        "4_Full_v2_NLP_Plus_History": FEATURE_NAMES_V2,
    }
    lr_params = v2_report["models"]["LogisticRegression"]["best_params"]
    rf_params = v2_report["models"]["RandomForest"]["best_params"]
    xgb_params = v2_report["models"]["XGBoost"]["best_params"]

    ablation: dict[str, Any] = {}
    for gname, cols in feature_groups.items():
        Xtr, Xva, Xex = X_train[cols], X_val[cols], X_ext[cols]
        ablation[gname] = {"feature_count": len(cols), "models": {}}

        models = {
            "LogisticRegression": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(**lr_params, max_iter=1500, random_state=RANDOM_STATE)),
                ]
            ),
            "RandomForest": CalibratedClassifierCV(
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("clf", RandomForestClassifier(**rf_params, n_jobs=2, random_state=RANDOM_STATE)),
                    ]
                ),
                method="isotonic",
                cv=5,
            ),
            "XGBoost": CalibratedClassifierCV(
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "clf",
                            xgb.XGBClassifier(
                                **xgb_params,
                                subsample=0.85,
                                colsample_bytree=0.8,
                                eval_metric="logloss",
                                n_jobs=2,
                                random_state=RANDOM_STATE,
                            ),
                        ),
                    ]
                ),
                method="isotonic",
                cv=5,
            ),
        }

        for mname, est in models.items():
            est.fit(Xtr, y_train)
            vp = est.predict_proba(Xva)[:, 1]
            ep = est.predict_proba(Xex)[:, 1]
            ablation[gname]["models"][mname] = {
                "josse_val_roc_auc": round(float(roc_auc_score(y_val, vp)), 4),
                "josse_val_pr_auc": round(float(average_precision_score(y_val, vp)), 4),
                "external_roc_auc": round(float(roc_auc_score(y_ext, ep)), 4),
                "external_pr_auc": round(float(average_precision_score(y_ext, ep)), 4),
            }
    return ablation


def run_phase7_external_eval() -> dict[str, Any]:
    eval_dir = ROOT_DIR / "research" / "evaluation"
    paper_dir = ROOT_DIR / "research" / "paper_artifacts"
    bundle_path = ROOT_DIR / "backend" / "ml_artifacts" / "effort_overrun_v2_bundle.joblib"
    ext_json = ROOT_DIR / "research" / "data" / "external" / "apache_post2020" / "apache_post2020_jira.json"

    bundle = joblib.load(bundle_path)
    v2_report = json.loads((eval_dir / "phase4_improved_metrics.json").read_text(encoding="utf-8"))

    # Load JOSSE Train/Val strictly to construct frozen baselines/models & verify zero overlap
    josse_df = load_clean_josse_with_resolved(ROOT_DIR / "research" / "data" / "external" / "josse")
    josse_keys = set(josse_df["issue_key"].astype(str))
    n = len(josse_df)
    tr_end = int(0.70 * n)
    va_end = int(0.85 * n)
    train_df = josse_df.iloc[:tr_end].copy()
    val_df = josse_df.iloc[tr_end:va_end].copy()
    y_train = train_df["is_effort_overrun"].to_numpy()
    y_val = val_df["is_effort_overrun"].to_numpy()
    train_prior = float(bundle["prior_overrun_rate"])

    hist_josse = compute_causal_historical_features(josse_df, prior_rate=train_prior)
    train_texts = (train_df["summary"].fillna("") + " " + train_df["description"].fillna("")).str.strip()
    val_texts = (val_df["summary"].fillna("") + " " + val_df["description"].fillna("")).str.strip()
    oof_tr, oof_va, _, nlp_pipe_check = compute_oof_tfidf_feature(
        train_texts, y_train, val_texts, val_texts
    )
    X_train = build_feature_frame(train_df, hist_josse.iloc[:tr_end], oof_tr)
    X_val = build_feature_frame(val_df, hist_josse.iloc[tr_end:va_end], oof_va)

    # Load Unseen Post-2020 Apache ASF Cohort
    ext_df, ext_audit = load_external_apache_df(ext_json, josse_keys)
    y_ext = ext_df["is_effort_overrun"].to_numpy()
    hist_ext = compute_causal_historical_features(ext_df, prior_rate=train_prior)
    ext_texts = (ext_df["summary"].fillna("") + " " + ext_df["description"].fillna("")).str.strip()
    ext_tfidf = bundle["nlp_text_pipeline"].predict_proba(ext_texts.to_numpy())[:, 1]
    X_ext = build_feature_frame(ext_df, hist_ext, ext_tfidf)

    # 1. Baselines on External Cohort
    baselines_ext: dict[str, Any] = {}
    dm = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    p_dm = dm.predict_proba(X_ext)[:, 1]
    baselines_ext["DummyMajority"] = {
        **evaluate_full(y_ext, p_dm, 0.5),
        "ece": expected_calibration_error(y_ext, p_dm),
    }

    ds = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE).fit(X_train, y_train)
    p_ds = ds.predict_proba(X_ext)[:, 1]
    baselines_ext["DummyStratified"] = {
        **evaluate_full(y_ext, p_ds, 0.5),
        "ece": expected_calibration_error(y_ext, p_ds),
    }

    hr = LogisticRegression(random_state=RANDOM_STATE).fit(X_train[["log_planned_hours"]], y_train)
    hr_t = v2_report["baselines"]["PlannedHoursBaseline"]["validation"]["threshold"]
    p_hr = hr.predict_proba(X_ext[["log_planned_hours"]])[:, 1]
    baselines_ext["PlannedHoursBaseline"] = {
        **evaluate_full(y_ext, p_hr, hr_t),
        "ece": expected_calibration_error(y_ext, p_hr),
    }

    # 2. Frozen ML Models Evaluated ONCE on External Cohort
    frozen_models, frozen_bases = _fit_frozen_family_models(X_train, y_train, v2_report)
    # Use the exact frozen saved bundle pipeline for the winning model
    frozen_models[bundle["model_name"]] = bundle["pipeline"]
    frozen_bases[bundle["model_name"]] = bundle["base_pipeline_for_shap"]

    ext_results: dict[str, Any] = {}
    ext_probs: dict[str, np.ndarray] = {}
    for mname, est in frozen_models.items():
        thresh = float(v2_report["models"][mname]["validation"]["threshold"])
        probs = est.predict_proba(X_ext)[:, 1]
        ext_probs[mname] = probs
        metrics = evaluate_full(y_ext, probs, thresh)
        metrics["ece"] = expected_calibration_error(y_ext, probs)
        ext_results[mname] = metrics
        print(
            f"[EXT {mname:18s}] Acc={metrics['accuracy']:.4f} Prec={metrics['precision']:.4f} "
            f"Rec={metrics['recall']:.4f} Spec={metrics['specificity']:.4f} FPR={metrics['false_positive_rate']:.4f} "
            f"F1={metrics['f1_score']:.4f} ROC={metrics['roc_auc']:.4f} PR={metrics['pr_auc']:.4f} "
            f"Brier={metrics['brier_score']:.4f} ECE={metrics['ece']:.4f}"
        )

    # 3. SHAP on External Cohort for Winning Frozen Model (LogisticRegression v2)
    win_name = bundle["model_name"]
    win_base = frozen_bases[win_name]
    imp = win_base.named_steps["imputer"]
    clf = win_base.named_steps["clf"]
    X_ext_imp = pd.DataFrame(imp.transform(X_ext), columns=FEATURE_NAMES_V2)

    if win_name == "LogisticRegression":
        sc = win_base.named_steps["scaler"]
        explainer = shap.LinearExplainer(clf, sc.transform(imp.transform(X_train)))
        sv = np.asarray(explainer.shap_values(sc.transform(X_ext_imp)))
    else:
        explainer = shap.TreeExplainer(clf)
        raw_sv = explainer.shap_values(X_ext_imp)
        arr = np.asarray(raw_sv)
        sv = arr[:, :, 1] if arr.ndim == 3 else arr

    ext_shap = sorted(
        [
            {"feature": f, "label": FEATURE_LABELS[f], "mean_abs_shap": round(float(v), 5)}
            for f, v in zip(FEATURE_NAMES_V2, np.abs(sv).mean(axis=0))
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    # 4. Feature Ablation Study
    ablation = run_ablation_study(X_train, y_train, X_val, y_val, X_ext, y_ext, v2_report)

    # 5. Publication Charts
    # Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (mname, m) in zip(axes, ext_results.items()):
        cm = np.array(m["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{mname} (External)\nAcc={m['accuracy']:.3f}, F1={m['f1_score']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1], ["Within Est.", "Overrun"])
        ax.set_yticks([0, 1], ["Within Est.", "Overrun"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(paper_dir / "phase7_external_confusion_matrices.png", dpi=180)
    plt.close(fig)

    # ROC Curves
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    for mname, yp in ext_probs.items():
        fpr_c, tpr_c, _ = roc_curve(y_ext, yp)
        ax.plot(fpr_c, tpr_c, lw=2, label=f"{mname} (AUC={ext_results[mname]['roc_auc']:.4f})")
    fpr_h, tpr_h, _ = roc_curve(y_ext, p_hr)
    ax.plot(fpr_h, tpr_h, lw=1.5, linestyle=":", label=f"PlannedHoursBaseline (AUC={baselines_ext['PlannedHoursBaseline']['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("External Post-2020 Apache Jira ROC Curves (Frozen Models)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "phase7_external_roc_curves.png", dpi=180)
    plt.close(fig)

    # PR Curves
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    for mname, yp in ext_probs.items():
        prec_c, rec_c, _ = precision_recall_curve(y_ext, yp)
        ax.plot(rec_c, prec_c, lw=2, label=f"{mname} (PR-AUC={ext_results[mname]['pr_auc']:.4f})")
    ax.axhline(float(y_ext.mean()), linestyle="--", color="gray", lw=1, label=f"Prevalence ({y_ext.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("External Post-2020 Apache Jira PR Curves (Frozen Models)")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "phase7_external_pr_curves.png", dpi=180)
    plt.close(fig)

    # Calibration Curves
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    for mname, yp in ext_probs.items():
        pt, pp = calibration_curve(y_ext, yp, n_bins=8, strategy="quantile")
        ax.plot(pp, pt, marker="o", lw=2, label=f"{mname} (Brier={ext_results[mname]['brier_score']:.4f}, ECE={ext_results[mname]['ece']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Fraction")
    ax.set_title("External Post-2020 Reliability / Calibration Curves")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "phase7_external_calibration.png", dpi=180)
    plt.close(fig)

    # External SHAP Bar & Beeswarm
    top_sh = list(reversed(ext_shap[:15]))
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    ax.barh([it["label"] for it in top_sh], [it["mean_abs_shap"] for it in top_sh], color="#2563eb")
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title(f"External Post-2020 Global SHAP Importance ({win_name})")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "phase7_external_shap_global.png", dpi=180)
    plt.close(fig)

    plt.figure(figsize=(8.4, 5.6))
    shap.summary_plot(sv, X_ext_imp.rename(columns=FEATURE_LABELS), show=False, max_display=15)
    plt.title(f"External Post-2020 SHAP Summary Plot ({win_name})")
    plt.tight_layout()
    plt.savefig(paper_dir / "phase7_external_shap_beeswarm.png", dpi=180)
    plt.close()

    # Ablation Chart
    groups = list(ablation.keys())
    g_labels = ["Metadata\n(12)", "+ NLP\n(16)", "+ History\n(18)", "Full v2\n(22)"]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for idx, (mname, col) in enumerate([("LogisticRegression", "#2563eb"), ("RandomForest", "#16a34a"), ("XGBoost", "#d97706")]):
        vals = [ablation[g]["models"][mname]["external_roc_auc"] for g in groups]
        ax.bar(x + (idx - 1) * 0.25, vals, 0.25, label=mname, color=col)
    ax.axhline(0.5, linestyle="--", color="gray", lw=1)
    ax.set_xticks(x, g_labels)
    ax.set_ylim(0.4, 0.78)
    ax.set_ylabel("External Holdout ROC-AUC")
    ax.set_title("Feature Group Ablation on Unseen Post-2020 Apache Jira Cohort")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "phase7_ml_ablation.png", dpi=180)
    plt.close(fig)

    report = {
        "experiment": "Phase 7 Independent External Evaluation & Feature Ablation",
        "external_dataset": "Apache Software Foundation Public Jira (Post-2020, Unseen Cohort)",
        "frozen_model_selected": win_name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_audit": ext_audit,
        "baselines": baselines_ext,
        "models": ext_results,
        "external_global_shap": ext_shap,
        "feature_ablation": ablation,
    }
    (eval_dir / "phase7_external_ml_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    run_phase7_external_eval()
