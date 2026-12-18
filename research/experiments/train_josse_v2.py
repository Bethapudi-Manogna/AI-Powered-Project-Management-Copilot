"""Phase 4 Improved Experiment (v2): NLP + Causal Historical Features + Calibration.

Preserves original phase4_metrics.json while evaluating improved Logistic Regression,
Random Forest, and XGBoost models against simple baselines on an untouched
chronological holdout test split.
"""

from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import heapq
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR / "research" / "experiments"))

from app.ml.features import (  # noqa: E402
    FEATURE_LABELS,
    FEATURE_NAMES_V2,
    JIRA_PRIORITY_MAP,
    RISK_THRESHOLDS,
    build_v2_feature_dict,
)
from train_josse_models import EXCLUDED_LEAKING_COLUMNS, _read_raw_jira_csv  # noqa: E402

RANDOM_STATE = 42


def load_clean_josse_with_resolved(data_dir: Path) -> pd.DataFrame:
    """Load JOSSE CSVs, deduplicate, and parse Created + Resolved for causal gating ONLY."""
    csv_files = sorted(data_dir.glob("*.csv"))
    all_rows: list[dict[str, Any]] = []
    for path in csv_files:
        # Read Resolved too ONLY as a causal visibility gate (Resolved < next Created)
        rows = _read_raw_jira_csv(path)
        with path.open("r", encoding="utf-8", errors="replace") as f:
            import csv
            csv.field_size_limit(10_000_000)
            reader = csv.reader((l.replace("\0", "") for l in f), quotechar='"', delimiter=",", quoting=csv.QUOTE_ALL)
            header = next(reader)
            res_idx = header.index("Resolved") if "Resolved" in header else None
            resolved_vals = []
            for raw in reader:
                if not raw:
                    continue
                resolved_vals.append(raw[res_idx].strip() if res_idx is not None and res_idx < len(raw) else "")
        for r, rv in zip(rows, resolved_vals):
            r["resolved_raw"] = rv
        all_rows.extend(rows)

    raw_df = pd.DataFrame(all_rows)
    raw_df["original_estimate_sec"] = pd.to_numeric(raw_df["original_estimate_raw"], errors="coerce")
    raw_df["time_spent_sec"] = pd.to_numeric(raw_df["time_spent_raw"], errors="coerce")
    raw_df["created_dt"] = pd.to_datetime(raw_df["created_raw"], format="mixed", errors="coerce", utc=True)
    raw_df["resolved_dt"] = pd.to_datetime(raw_df["resolved_raw"], format="mixed", errors="coerce", utc=True)

    labeled = raw_df[
        (raw_df["original_estimate_sec"] > 0)
        & (raw_df["time_spent_sec"] >= 0)
        & (raw_df["created_dt"].notna())
        & (raw_df["issue_key"] != "")
    ].copy()

    labeled = labeled.sort_values("created_dt", ascending=True)
    labeled = labeled.drop_duplicates(subset=["issue_key"], keep="first")
    labeled["content_fp"] = (
        labeled["summary"].str.lower().str.strip()
        + "||"
        + labeled["original_estimate_sec"].astype(str)
        + "||"
        + labeled["created_raw"].astype(str)
    )
    labeled = labeled.drop_duplicates(subset=["content_fp"], keep="first").drop(columns=["content_fp"])
    labeled = labeled.sort_values("created_dt", ascending=True).reset_index(drop=True)
    labeled["is_effort_overrun"] = (labeled["time_spent_sec"] > labeled["original_estimate_sec"]).astype(int)
    labeled["planned_hours"] = labeled["original_estimate_sec"] / 3600.0
    return labeled


def compute_causal_historical_features(df: pd.DataFrame, prior_rate: float) -> pd.DataFrame:
    """Compute strictly causal workload/velocity features using only tasks created/resolved earlier."""
    n = len(df)
    proj_open_30d = np.zeros(n, dtype=float)
    assignee_open_30d = np.zeros(n, dtype=float)
    proj_overrun_rate = np.full(n, prior_rate, dtype=float)
    assignee_overrun_rate = np.full(n, prior_rate, dtype=float)
    proj_mean_hours = np.full(n, 4.0, dtype=float)
    proj_prior_cnt = np.zeros(n, dtype=int)

    # Min-heap of (resolved_ts, project_key, assignee, is_overrun) for strictly causal resolved rates
    resolved_heap: list[tuple[float, str, str, int]] = []
    proj_resolved_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [overruns, total]
    assignee_resolved_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    # Sliding 30-day window of created issues: (created_ts, resolved_ts_or_inf, project_key, assignee)
    window_30d: deque[tuple[float, float, str, str]] = deque()
    proj_hours_sum: dict[str, float] = defaultdict(float)
    proj_hours_cnt: dict[str, int] = defaultdict(int)

    alpha_proj = 10.0
    alpha_assignee = 8.0
    thirty_days_sec = 30.0 * 86400.0

    for i, row in enumerate(df.itertuples(index=False)):
        t_created = row.created_dt.timestamp()
        proj = str(row.project_key or row.ecosystem)
        assignee = str(row.assignee or "").strip().lower()

        # 1. Reveal outcomes ONLY for tasks whose Resolved timestamp < current Created timestamp
        while resolved_heap and resolved_heap[0][0] < t_created:
            _, r_proj, r_assg, r_over = heapq.heappop(resolved_heap)
            proj_resolved_counts[r_proj][0] += r_over
            proj_resolved_counts[r_proj][1] += 1
            if r_assg:
                assignee_resolved_counts[r_assg][0] += r_over
                assignee_resolved_counts[r_assg][1] += 1

        # 2. Evict items older than 30 days from open load window
        while window_30d and window_30d[0][0] < t_created - thirty_days_sec:
            window_30d.popleft()

        # Count active unresolved issues in last 30 days at t_created
        p_open = 0
        a_open = 0
        for _, w_res_ts, w_proj, w_assg in window_30d:
            if w_res_ts > t_created:
                if w_proj == proj:
                    p_open += 1
                if assignee and w_assg == assignee:
                    a_open += 1

        proj_open_30d[i] = float(p_open)
        assignee_open_30d[i] = float(a_open)

        p_over, p_tot = proj_resolved_counts[proj]
        proj_overrun_rate[i] = (p_over + alpha_proj * prior_rate) / (p_tot + alpha_proj)

        if assignee:
            a_over, a_tot = assignee_resolved_counts[assignee]
            assignee_overrun_rate[i] = (a_over + alpha_assignee * prior_rate) / (a_tot + alpha_assignee)
        else:
            assignee_overrun_rate[i] = prior_rate

        if proj_hours_cnt[proj] > 0:
            proj_mean_hours[i] = proj_hours_sum[proj] / proj_hours_cnt[proj]
        proj_prior_cnt[i] = proj_hours_cnt[proj]

        # Push current task for future tasks
        proj_hours_sum[proj] += float(row.planned_hours)
        proj_hours_cnt[proj] += 1

        if pd.notna(row.resolved_dt):
            res_ts = row.resolved_dt.timestamp()
            heapq.heappush(resolved_heap, (res_ts, proj, assignee, int(row.is_effort_overrun)))
        else:
            res_ts = float("inf")
        window_30d.append((t_created, res_ts, proj, assignee))

    return pd.DataFrame(
        {
            "hist_proj_open_load_30d": proj_open_30d,
            "hist_assignee_open_load_30d": assignee_open_30d,
            "hist_proj_resolved_overrun_rate": proj_overrun_rate,
            "hist_assignee_resolved_overrun_rate": assignee_overrun_rate,
            "hist_proj_mean_planned_hours": proj_mean_hours,
            "hist_proj_prior_count": proj_prior_cnt,
        }
    )


def compute_oof_tfidf_feature(
    train_texts: pd.Series,
    y_train: np.ndarray,
    val_texts: pd.Series,
    test_texts: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Pipeline]:
    """Fit TF-IDF + LogisticRegression strictly on Train (OOF for Train) with zero leakage."""
    def make_pipe() -> Pipeline:
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=1200,
                        ngram_range=(1, 2),
                        min_df=5,
                        sublinear_tf=True,
                        stop_words="english",
                    ),
                ),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE)),
            ]
        )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_train = np.zeros(len(train_texts), dtype=float)
    texts_arr = train_texts.to_numpy()
    for tr_idx, hold_idx in skf.split(texts_arr, y_train):
        fold_pipe = make_pipe()
        fold_pipe.fit(texts_arr[tr_idx], y_train[tr_idx])
        oof_train[hold_idx] = fold_pipe.predict_proba(texts_arr[hold_idx])[:, 1]

    final_text_pipe = make_pipe()
    final_text_pipe.fit(texts_arr, y_train)
    val_scores = final_text_pipe.predict_proba(val_texts.to_numpy())[:, 1]
    test_scores = final_text_pipe.predict_proba(test_texts.to_numpy())[:, 1]
    return oof_train, val_scores, test_scores, final_text_pipe


def find_balanced_threshold(y_val: np.ndarray, val_prob: np.ndarray) -> float:
    """Choose threshold on Validation maximizing F1 while enforcing Specificity >= 0.60 (or best Youden J)."""
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.75, 56):
        preds = (val_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
        spec = tn / max(1, tn + fp)
        if spec >= 0.60:
            score = float(f1_score(y_val, preds, zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_thresh = float(thresh)
    if best_f1 > 0:
        return round(best_thresh, 2)

    # Fallback: maximize Youden's J = Sensitivity + Specificity - 1
    best_j = -1.0
    for thresh in np.linspace(0.20, 0.75, 56):
        preds = (val_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
        tpr = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        j = tpr + spec - 1.0
        if j > best_j:
            best_j = j
            best_thresh = float(thresh)
    return round(best_thresh, 2)


def evaluate_full(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    preds = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    specificity = tn / max(1, tn + fp)
    fpr = fp / max(1, tn + fp)
    roc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "false_positive_rate": round(float(fpr), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(roc, 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def build_feature_frame(
    df_slice: pd.DataFrame,
    hist_slice: pd.DataFrame,
    tfidf_scores: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for row, hist, tfidf_val in zip(
        df_slice.itertuples(index=False),
        hist_slice.itertuples(index=False),
        tfidf_scores,
    ):
        prio_norm = JIRA_PRIORITY_MAP.get(str(row.priority).lower().strip(), 2)
        rows.append(
            build_v2_feature_dict(
                planned_hours=float(row.planned_hours),
                priority_level=prio_norm,
                dependency_count=int(row.dependency_count),
                title=str(row.summary),
                description=str(row.description),
                has_assignee=bool(str(row.assignee).strip()),
                created_dayofweek=int(row.created_dt.weekday()),
                created_month=int(row.created_dt.month),
                nlp_tfidf_risk_score=float(tfidf_val),
                hist_proj_open_load_30d=float(hist.hist_proj_open_load_30d),
                hist_assignee_open_load_30d=float(hist.hist_assignee_open_load_30d),
                hist_proj_resolved_overrun_rate=float(hist.hist_proj_resolved_overrun_rate),
                hist_assignee_resolved_overrun_rate=float(hist.hist_assignee_resolved_overrun_rate),
                hist_proj_mean_planned_hours=float(hist.hist_proj_mean_planned_hours),
                hist_proj_prior_count=int(hist.hist_proj_prior_count),
            )
        )
    return pd.DataFrame(rows, columns=FEATURE_NAMES_V2)


def run_v2_experiment() -> dict[str, Any]:
    data_dir = ROOT_DIR / "research" / "data" / "external" / "josse"
    eval_dir = ROOT_DIR / "research" / "evaluation"
    paper_dir = ROOT_DIR / "research" / "paper_artifacts"
    bundle_path = ROOT_DIR / "backend" / "ml_artifacts" / "effort_overrun_v2_bundle.joblib"
    eval_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)

    df = load_clean_josse_with_resolved(data_dir)
    n = len(df)
    tr_end = int(0.70 * n)
    va_end = int(0.85 * n)

    train_df = df.iloc[:tr_end].copy()
    val_df = df.iloc[tr_end:va_end].copy()
    test_df = df.iloc[va_end:].copy()

    # Chronological & non-overlap assertions
    assert train_df["created_dt"].max() <= val_df["created_dt"].min()
    assert val_df["created_dt"].max() <= test_df["created_dt"].min()
    assert set(train_df["issue_key"]).isdisjoint(set(val_df["issue_key"]))
    assert set(train_df["issue_key"]).isdisjoint(set(test_df["issue_key"]))
    assert set(val_df["issue_key"]).isdisjoint(set(test_df["issue_key"]))

    train_prior = float(train_df["is_effort_overrun"].mean())
    hist_all = compute_causal_historical_features(df, prior_rate=train_prior)

    train_texts = (train_df["summary"].fillna("") + " " + train_df["description"].fillna("")).str.strip()
    val_texts = (val_df["summary"].fillna("") + " " + val_df["description"].fillna("")).str.strip()
    test_texts = (test_df["summary"].fillna("") + " " + test_df["description"].fillna("")).str.strip()

    y_train = train_df["is_effort_overrun"].to_numpy()
    y_val = val_df["is_effort_overrun"].to_numpy()
    y_test = test_df["is_effort_overrun"].to_numpy()

    oof_tr, oof_va, oof_te, nlp_text_pipe = compute_oof_tfidf_feature(
        train_texts, y_train, val_texts, test_texts
    )

    X_train = build_feature_frame(train_df, hist_all.iloc[:tr_end], oof_tr)
    X_val = build_feature_frame(val_df, hist_all.iloc[tr_end:va_end], oof_va)
    X_test = build_feature_frame(test_df, hist_all.iloc[va_end:], oof_te)

    # 1. Simple Baselines
    baselines: dict[str, Any] = {}
    dummy_maj = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baselines["DummyMajority"] = {
        "validation": evaluate_full(y_val, dummy_maj.predict_proba(X_val)[:, 1], 0.5),
        "test": evaluate_full(y_test, dummy_maj.predict_proba(X_test)[:, 1], 0.5),
    }

    dummy_strat = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE).fit(X_train, y_train)
    baselines["DummyStratified"] = {
        "validation": evaluate_full(y_val, dummy_strat.predict_proba(X_val)[:, 1], 0.5),
        "test": evaluate_full(y_test, dummy_strat.predict_proba(X_test)[:, 1], 0.5),
    }

    hours_rule = LogisticRegression(random_state=RANDOM_STATE).fit(
        X_train[["log_planned_hours"]], y_train
    )
    hr_thresh = find_balanced_threshold(y_val, hours_rule.predict_proba(X_val[["log_planned_hours"]])[:, 1])
    baselines["PlannedHoursBaseline"] = {
        "validation": evaluate_full(y_val, hours_rule.predict_proba(X_val[["log_planned_hours"]])[:, 1], hr_thresh),
        "test": evaluate_full(y_test, hours_rule.predict_proba(X_test[["log_planned_hours"]])[:, 1], hr_thresh),
    }

    # 2. Tune LogisticRegression, RandomForest, and XGBoost strictly on Validation
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    spw_bal = round(neg / max(1, pos), 3)

    configs: dict[str, list[tuple[dict[str, Any], Pipeline]]] = {
        "LogisticRegression": [],
        "RandomForest": [],
        "XGBoost": [],
    }
    for c_val in (0.02, 0.1, 0.5, 1.5):
        for cw in (None, "balanced"):
            configs["LogisticRegression"].append(
                (
                    {"C": c_val, "class_weight": cw},
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                            ("clf", LogisticRegression(C=c_val, class_weight=cw, max_iter=1500, random_state=RANDOM_STATE)),
                        ]
                    ),
                )
            )

    for n_est in (300, 500):
        for depth in (5, 8, 12):
            for leaf in (5, 12):
                for cw in (None, "balanced_subsample"):
                    configs["RandomForest"].append(
                        (
                            {"n_estimators": n_est, "max_depth": depth, "min_samples_leaf": leaf, "class_weight": cw},
                            Pipeline(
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
                            ),
                        )
                    )

    for n_est in (150, 300):
        for depth in (3, 4, 6):
            for lr in (0.02, 0.05):
                for reg_lambda in (1.0, 5.0):
                    for spw in (1.0, spw_bal):
                        configs["XGBoost"].append(
                            (
                                {
                                    "n_estimators": n_est,
                                    "max_depth": depth,
                                    "learning_rate": lr,
                                    "reg_lambda": reg_lambda,
                                    "scale_pos_weight": spw,
                                },
                                Pipeline(
                                    [
                                        ("imputer", SimpleImputer(strategy="median")),
                                        (
                                            "clf",
                                            xgb.XGBClassifier(
                                                n_estimators=n_est,
                                                max_depth=depth,
                                                learning_rate=lr,
                                                reg_lambda=reg_lambda,
                                                subsample=0.85,
                                                colsample_bytree=0.8,
                                                scale_pos_weight=spw,
                                                eval_metric="logloss",
                                                n_jobs=2,
                                                random_state=RANDOM_STATE,
                                            ),
                                        ),
                                    ]
                                ),
                            )
                        )

    model_results: dict[str, Any] = {}
    best_calibrated: dict[str, Any] = {}
    best_base_pipes: dict[str, Pipeline] = {}

    for m_name, cfg_list in configs.items():
        best_val_rank = (-1.0, -1.0)
        best_params = None
        best_base_pipe = None
        for params, pipe in cfg_list:
            pipe.fit(X_train, y_train)
            vp = pipe.predict_proba(X_val)[:, 1]
            score = (float(roc_auc_score(y_val, vp)), float(average_precision_score(y_val, vp)))
            if score > best_val_rank:
                best_val_rank = score
                best_params = params
                best_base_pipe = pipe

        assert best_base_pipe is not None and best_params is not None
        best_base_pipe.fit(X_train, y_train)
        best_base_pipes[m_name] = best_base_pipe

        # Compare uncalibrated vs sigmoid vs isotonic calibration strictly on Validation Brier score
        cal_candidates: dict[str, Any] = {"uncalibrated": best_base_pipe}
        for method in ("sigmoid", "isotonic"):
            cal = CalibratedClassifierCV(best_base_pipe, method=method, cv=5)
            cal.fit(X_train, y_train)
            cal_candidates[method] = cal

        best_cal_method = min(
            cal_candidates.keys(),
            key=lambda meth: float(brier_score_loss(y_val, cal_candidates[meth].predict_proba(X_val)[:, 1])),
        )
        chosen_model = cal_candidates[best_cal_method]
        best_calibrated[m_name] = chosen_model

        val_prob = chosen_model.predict_proba(X_val)[:, 1]
        opt_thresh = find_balanced_threshold(y_val, val_prob)
        val_metrics = evaluate_full(y_val, val_prob, opt_thresh)
        uncal_val_brier = round(float(brier_score_loss(y_val, best_base_pipe.predict_proba(X_val)[:, 1])), 4)

        # Evaluate ONCE on untouched holdout Test set
        test_prob = chosen_model.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_full(y_test, test_prob, opt_thresh)

        model_results[m_name] = {
            "best_params": best_params,
            "calibration_method": best_cal_method,
            "uncalibrated_val_brier": uncal_val_brier,
            "validation": val_metrics,
            "test": test_metrics,
        }
        print(
            f"[{m_name:18s}] cal={best_cal_method:12s} | "
            f"Val ROC={val_metrics['roc_auc']:.4f} PR={val_metrics['pr_auc']:.4f} F1={val_metrics['f1_score']:.4f} Spec={val_metrics['specificity']:.4f} | "
            f"Test ROC={test_metrics['roc_auc']:.4f} PR={test_metrics['pr_auc']:.4f} F1={test_metrics['f1_score']:.4f} Acc={test_metrics['accuracy']:.4f} FPR={test_metrics['false_positive_rate']:.4f}"
        )

    winner_name = max(
        model_results.keys(),
        key=lambda m: (model_results[m]["validation"]["roc_auc"], model_results[m]["validation"]["pr_auc"]),
    )
    winner_cal = best_calibrated[winner_name]
    winner_base_pipe = best_base_pipes[winner_name]
    winner_thresh = model_results[winner_name]["validation"]["threshold"]

    # 3. SHAP Explanations using winning base estimator on Test
    imputer = winner_base_pipe.named_steps["imputer"]
    clf = winner_base_pipe.named_steps["clf"]
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=FEATURE_NAMES_V2)

    if winner_name == "LogisticRegression":
        scaler = winner_base_pipe.named_steps["scaler"]
        X_tr_sc = scaler.transform(imputer.transform(X_train))
        X_te_sc = scaler.transform(X_test_imp)
        explainer = shap.LinearExplainer(clf, X_tr_sc)
        shap_vals = np.asarray(explainer.shap_values(X_te_sc))
    else:
        explainer = shap.TreeExplainer(clf)
        raw_sv = explainer.shap_values(X_test_imp)
        arr = np.asarray(raw_sv)
        shap_vals = arr[:, :, 1] if arr.ndim == 3 else arr

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    global_shap = sorted(
        [
            {"feature": f, "label": FEATURE_LABELS[f], "mean_abs_shap": round(float(v), 5)}
            for f, v in zip(FEATURE_NAMES_V2, mean_abs_shap)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    # 4. Charts
    # Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (m_name, res) in zip(axes, model_results.items()):
        cm = np.array(res["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{m_name} (v2)\nAcc={res['test']['accuracy']:.3f}, F1={res['test']['f1_score']:.3f}")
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
    fig.savefig(paper_dir / "improved_confusion_matrices.png", dpi=180)
    plt.close(fig)

    # ROC Curves
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    for m_name, mdl in best_calibrated.items():
        yp = mdl.predict_proba(X_test)[:, 1]
        fpr_c, tpr_c, _ = roc_curve(y_test, yp)
        ax.plot(fpr_c, tpr_c, lw=2, label=f"{m_name} (AUC={model_results[m_name]['test']['roc_auc']:.4f})")
    hr_p = hours_rule.predict_proba(X_test[["log_planned_hours"]])[:, 1]
    fpr_h, tpr_h, _ = roc_curve(y_test, hr_p)
    ax.plot(fpr_h, tpr_h, lw=1.5, linestyle=":", label=f"PlannedHoursBaseline (AUC={baselines['PlannedHoursBaseline']['test']['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Improved (v2) ROC Curves on Untouched Chronological Test Split")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "improved_roc_curves.png", dpi=180)
    plt.close(fig)

    # PR Curves
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    for m_name, mdl in best_calibrated.items():
        yp = mdl.predict_proba(X_test)[:, 1]
        prec_c, rec_c, _ = precision_recall_curve(y_test, yp)
        ax.plot(rec_c, prec_c, lw=2, label=f"{m_name} (PR-AUC={model_results[m_name]['test']['pr_auc']:.4f})")
    ax.axhline(float(y_test.mean()), linestyle="--", color="gray", lw=1, label=f"Prevalence ({y_test.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Improved (v2) Precision-Recall Curves (Test Split)")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "improved_pr_curves.png", dpi=180)
    plt.close(fig)

    # Calibration Curves
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    for m_name, mdl in best_calibrated.items():
        yp = mdl.predict_proba(X_test)[:, 1]
        prob_true, prob_pred = calibration_curve(y_test, yp, n_bins=8, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", lw=2, label=f"{m_name} (Brier={model_results[m_name]['test']['brier_score']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Fraction")
    ax.set_title("Reliability / Calibration Curves (Test Split)")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "improved_calibration_curves.png", dpi=180)
    plt.close(fig)

    # SHAP Global Bar
    top_items = list(reversed(global_shap[:15]))
    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    ax.barh([it["label"] for it in top_items], [it["mean_abs_shap"] for it in top_items], color="#2563eb")
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title(f"Improved (v2) Global SHAP Feature Importance ({winner_name})")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "improved_shap_global.png", dpi=180)
    plt.close(fig)

    # SHAP Beeswarm
    plt.figure(figsize=(8.4, 5.6))
    shap.summary_plot(shap_vals, X_test_imp.rename(columns=FEATURE_LABELS), show=False, max_display=15)
    plt.title(f"Improved (v2) SHAP Summary Plot ({winner_name})")
    plt.tight_layout()
    plt.savefig(paper_dir / "improved_shap_beeswarm.png", dpi=180)
    plt.close()

    # Load original Phase 4 baseline report for side-by-side comparison
    orig_report = json.loads((eval_dir / "phase4_metrics.json").read_text(encoding="utf-8"))
    orig_rf_test = orig_report["models"]["RandomForest"]["test"]
    new_win_test = model_results[winner_name]["test"]

    # Before vs After bar chart
    comp_keys = ["accuracy", "roc_auc", "pr_auc", "f1_score", "specificity"]
    comp_labels = ["Accuracy", "ROC-AUC", "PR-AUC", "F1-Score", "Specificity"]
    orig_rf_spec = orig_rf_test["confusion_matrix"][0][0] / (
        orig_rf_test["confusion_matrix"][0][0] + orig_rf_test["confusion_matrix"][0][1]
    )
    before_vals = [orig_rf_test["accuracy"], orig_rf_test["roc_auc"], orig_rf_test["pr_auc"], orig_rf_test["f1_score"], round(orig_rf_spec, 4)]
    after_vals = [new_win_test[k] for k in comp_keys]

    x = np.arange(len(comp_labels))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar(x - 0.18, before_vals, 0.35, label="Before (Phase 4 RF)", color="#94a3b8")
    ax.bar(x + 0.18, after_vals, 0.35, label=f"After (Phase 4 v2 {winner_name})", color="#2563eb")
    ax.set_xticks(x, comp_labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Before vs. After Phase 4 Improvement (Untouched Holdout Test Split)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(paper_dir / "improved_before_after.png", dpi=180)
    plt.close(fig)

    report = {
        "experiment": "Phase 4 Improved (v2): Prediction-Time NLP + Causal Historical Features + Calibration",
        "dataset": "JOSSE Raw Jira CSVs (Spring, JBoss, Apache ASF)",
        "target_definition": "is_effort_overrun = 1 if Time Spent > Original Estimate else 0",
        "random_state": RANDOM_STATE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_count": len(FEATURE_NAMES_V2),
        "features": FEATURE_NAMES_V2,
        "excluded_leaking_columns": EXCLUDED_LEAKING_COLUMNS,
        "splits": orig_report["splits"],
        "selection_criterion": "Validation ROC-AUC (tie-breaker: Validation PR-AUC); calibration by Validation Brier Score; threshold maximizing Validation F1 with Specificity >= 0.60",
        "selected_model": winner_name,
        "selected_threshold": winner_thresh,
        "baselines": baselines,
        "models": model_results,
        "global_shap_importance": global_shap,
        "before_vs_after_test": {
            "before_model": "RandomForest (v1)",
            "before": {**orig_rf_test, "specificity": round(orig_rf_spec, 4), "false_positive_rate": round(1 - orig_rf_spec, 4)},
            "after_model": f"{winner_name} (v2, {model_results[winner_name]['calibration_method']})",
            "after": new_win_test,
        },
    }
    (eval_dir / "phase4_improved_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    bg_imp = winner_base_pipe.named_steps["imputer"].transform(X_train.iloc[:150])
    bundle_v2 = {
        "version": "v2",
        "model_name": winner_name,
        "pipeline": winner_cal,
        "base_pipeline_for_shap": winner_base_pipe,
        "nlp_text_pipeline": nlp_text_pipe,
        "prior_overrun_rate": train_prior,
        "decision_threshold": winner_thresh,
        "feature_names": FEATURE_NAMES_V2,
        "feature_labels": FEATURE_LABELS,
        "risk_thresholds": RISK_THRESHOLDS,
        "global_shap_importance": global_shap,
        "shap_background_imputed": bg_imp,
        "selected_metrics": model_results[winner_name],
        "all_model_metrics": model_results,
        "baselines": baselines,
        "before_vs_after_test": report["before_vs_after_test"],
        "dataset_summary": orig_report["splits"] | {"final_clean_rows": len(df), "overrun_rate": round(float(df["is_effort_overrun"].mean()), 4)},
        "trained_at_utc": report["generated_at_utc"],
    }
    joblib.dump(bundle_v2, bundle_path)
    print(f"\nSelected winner: {winner_name} (threshold={winner_thresh})")
    print("Before vs After Test:", json.dumps(report["before_vs_after_test"], indent=2))
    return report


if __name__ == "__main__":
    run_v2_experiment()
