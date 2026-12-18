"""Deep Integrity & Bias Audit of External Post-2020 Apache Jira Dataset & Frozen ML Evaluation.

Checks:
1. Unresolved issues, status/resolution breakdown, and zero/right-censored time spent.
2. Live Apache Jira changelog inspection across the 560 external issues for post-creation
   mutations of Original Estimate, Priority, Assignee, Summary, Description, and Issue Links.
3. Sensitivity comparison of frozen v2 models on the Resolved & Non-Zero TimeSpent uncensored subset
   (without re-tuning or modifying any production model).
"""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import ssl
import sys
import urllib.parse
import urllib.request

import certifi
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR / "research" / "experiments"))

from evaluate_phase7_external import (  # noqa: E402
    _fit_frozen_family_models,
    expected_calibration_error,
    load_external_apache_df,
)
from train_josse_v2 import (  # noqa: E402
    build_feature_frame,
    compute_causal_historical_features,
    compute_oof_tfidf_feature,
    load_clean_josse_with_resolved,
)

APACHE_SEARCH_URL = "https://issues.apache.org/jira/rest/api/2/search"


def _fetch_changelogs_for_keys(keys: list[str]) -> dict[str, dict]:
    ctx = ssl.create_default_context(cafile=certifi.where())
    details: dict[str, dict] = {}
    batch_size = 50
    for i in range(0, len(keys), batch_size):
        chunk = keys[i : i + batch_size]
        jql = "key in (" + ",".join(chunk) + ")"
        params = urllib.parse.urlencode(
            {
                "jql": jql,
                "maxResults": batch_size,
                "fields": "key,status,resolution,created,updated,resolutiondate,timeoriginalestimate,timespent",
                "expand": "changelog",
            }
        )
        req = urllib.request.Request(
            f"{APACHE_SEARCH_URL}?{params}",
            headers={"User-Agent": "PM-Copilot-Phase7-Audit"},
        )
        with urllib.request.urlopen(req, context=ctx, timeout=45) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for item in payload.get("issues", []):
            details[item["key"]] = item
    return details


def _eval_subset(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "overrun_rate": round(float(y_true.mean()), 4),
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "specificity": round(float(spec), 4),
        "false_positive_rate": round(float(fpr), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "ece": round(float(expected_calibration_error(y_true, probs)), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def run_audit() -> dict:
    eval_dir = ROOT_DIR / "research" / "evaluation"
    ext_json = ROOT_DIR / "research" / "data" / "external" / "apache_post2020" / "apache_post2020_jira.json"
    bundle = joblib.load(ROOT_DIR / "backend" / "ml_artifacts" / "effort_overrun_v2_bundle.joblib")
    v2_report = json.loads((eval_dir / "phase4_improved_metrics.json").read_text(encoding="utf-8"))

    josse_df = load_clean_josse_with_resolved(ROOT_DIR / "research" / "data" / "external" / "josse")
    josse_keys = set(josse_df["issue_key"].astype(str))
    n_j = len(josse_df)
    tr_end = int(0.70 * n_j)
    train_df = josse_df.iloc[:tr_end].copy()
    y_train = train_df["is_effort_overrun"].to_numpy()
    train_prior = float(bundle["prior_overrun_rate"])

    hist_josse = compute_causal_historical_features(josse_df, prior_rate=train_prior)
    train_texts = (train_df["summary"].fillna("") + " " + train_df["description"].fillna("")).str.strip()
    oof_tr, _, _, _ = compute_oof_tfidf_feature(train_texts, y_train, train_texts, train_texts)
    X_train = build_feature_frame(train_df, hist_josse.iloc[:tr_end], oof_tr)

    ext_df, _ = load_external_apache_df(ext_json, josse_keys)
    hist_ext = compute_causal_historical_features(ext_df, prior_rate=train_prior)
    ext_texts = (ext_df["summary"].fillna("") + " " + ext_df["description"].fillna("")).str.strip()
    ext_tfidf = bundle["nlp_text_pipeline"].predict_proba(ext_texts.to_numpy())[:, 1]
    X_ext = build_feature_frame(ext_df, hist_ext, ext_tfidf)
    y_all = ext_df["is_effort_overrun"].to_numpy()

    keys = ext_df["issue_key"].tolist()
    print(f"Fetching live changelogs & status/resolution for {len(keys)} external Apache Jira issues...")
    live_map = _fetch_changelogs_for_keys(keys)

    status_counts: Counter[str] = Counter()
    resolution_counts: Counter[str] = Counter()
    unresolved_count = 0
    unresolved_with_zero_spent = 0
    unresolved_within_estimate = 0
    resolved_count = 0
    resolved_with_zero_spent = 0
    timespent_zero_total = 0

    mutated_after_creation: Counter[str] = Counter()
    issues_with_any_feature_mutation = 0
    issues_with_orig_est_mutation = 0
    changelog_inspected = 0
    missing_from_live = 0

    resolved_uncensored_mask: list[bool] = []
    # Also compute mask for fully immutable originalEstimate & resolved & timespent>0
    immutable_est_resolved_mask: list[bool] = []

    for idx, row in ext_df.iterrows():
        key = str(row["issue_key"])
        ts = float(row["time_spent_sec"])
        oe = float(row["original_estimate_sec"])
        if ts == 0:
            timespent_zero_total += 1

        item = live_map.get(key)
        if not item:
            missing_from_live += 1
            res_flag = pd.notna(row["resolved_dt"]) and ts > 0
            resolved_uncensored_mask.append(res_flag)
            immutable_est_resolved_mask.append(res_flag)
            continue

        changelog_inspected += 1
        fields = item.get("fields") or {}
        st_name = (fields.get("status") or {}).get("name") or "Unknown"
        res_obj = fields.get("resolution")
        res_name = res_obj.get("name") if isinstance(res_obj, dict) else "Unresolved"
        res_date = fields.get("resolutiondate")

        status_counts[st_name] += 1
        resolution_counts[res_name] += 1

        is_resolved = bool(res_obj is not None or res_date)
        if is_resolved:
            resolved_count += 1
            if ts == 0:
                resolved_with_zero_spent += 1
        else:
            unresolved_count += 1
            if ts == 0:
                unresolved_with_zero_spent += 1
            if ts <= oe:
                unresolved_within_estimate += 1

        resolved_uncensored_mask.append(is_resolved and ts > 0)

        histories = (item.get("changelog") or {}).get("histories") or []
        created_ts = pd.Timestamp(fields.get("created"))
        fields_changed_for_issue: set[str] = set()
        orig_est_changed = False
        for h in histories:
            h_ts = pd.Timestamp(h.get("created"))
            if pd.isna(h_ts) or pd.isna(created_ts) or h_ts <= created_ts:
                continue
            for ch_item in h.get("items") or []:
                fname = str(ch_item.get("field") or "").lower()
                if fname in {
                    "timeoriginalestimate",
                    "priority",
                    "assignee",
                    "summary",
                    "description",
                    "link",
                    "issuetype",
                }:
                    fields_changed_for_issue.add(fname)
                if fname == "timeoriginalestimate":
                    orig_est_changed = True
        if orig_est_changed:
            issues_with_orig_est_mutation += 1
        if fields_changed_for_issue:
            issues_with_any_feature_mutation += 1
            for fn in fields_changed_for_issue:
                mutated_after_creation[fn] += 1
        immutable_est_resolved_mask.append(is_resolved and ts > 0 and not orig_est_changed)

    frozen_models, _ = _fit_frozen_family_models(X_train, y_train, v2_report)
    frozen_models[bundle["model_name"]] = bundle["pipeline"]

    mask = np.array(resolved_uncensored_mask, dtype=bool)
    mask_cens = ~mask
    mask_immut = np.array(immutable_est_resolved_mask, dtype=bool)

    frozen_sensitivity = {
        "full_n560": {},
        "resolved_and_timespent_gt0": {},
        "resolved_timespent_gt0_and_unmodified_estimate": {},
    }
    for name in ["LogisticRegression", "RandomForest", "XGBoost"]:
        est = frozen_models[name]
        thresh = float(v2_report["models"][name]["validation"]["threshold"])
        probs = est.predict_proba(X_ext)[:, 1]
        frozen_sensitivity["full_n560"][name] = _eval_subset(y_all, probs, thresh)
        frozen_sensitivity["resolved_and_timespent_gt0"][name] = _eval_subset(y_all[mask], probs[mask], thresh)
        frozen_sensitivity["resolved_timespent_gt0_and_unmodified_estimate"][name] = _eval_subset(
            y_all[mask_immut], probs[mask_immut], thresh
        )

    audit_report = {
        "audit_name": "Phase 7 Pre-Phase-8 External Dataset Integrity & Censoring Audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_external_records": len(ext_df),
        "live_changelog_inspected": changelog_inspected,
        "missing_from_live_api": missing_from_live,
        "label_completeness_and_censoring": {
            "resolved_issues": resolved_count,
            "unresolved_issues": unresolved_count,
            "unresolved_rate": round(unresolved_count / max(len(ext_df), 1), 4),
            "timespent_zero_total": timespent_zero_total,
            "unresolved_with_zero_timespent": unresolved_with_zero_spent,
            "unresolved_labeled_within_estimate_censored": unresolved_within_estimate,
            "resolved_with_zero_timespent": resolved_with_zero_spent,
            "strictly_uncensored_resolved_timespent_gt0": int(mask.sum()),
            "strictly_uncensored_and_unmodified_estimate": int(mask_immut.sum()),
            "censored_or_incomplete_count": int(mask_cens.sum()),
            "uncensored_overrun_rate": round(float(y_all[mask].mean()), 4),
            "censored_overrun_rate": round(float(y_all[mask_cens].mean()), 4) if mask_cens.sum() > 0 else 0.0,
            "top_statuses": dict(status_counts.most_common(10)),
            "top_resolutions": dict(resolution_counts.most_common(10)),
        },
        "post_creation_mutability_changelog": {
            "issues_with_any_audited_field_mutated_after_creation": issues_with_any_feature_mutation,
            "rate_any_audited_field_mutated": round(issues_with_any_feature_mutation / max(changelog_inspected, 1), 4),
            "issues_with_original_estimate_mutated_after_creation": issues_with_orig_est_mutation,
            "rate_original_estimate_mutated": round(issues_with_orig_est_mutation / max(changelog_inspected, 1), 4),
            "mutations_by_field": {
                k: {
                    "count": int(v),
                    "rate": round(int(v) / max(changelog_inspected, 1), 4),
                }
                for k, v in mutated_after_creation.most_common()
            },
        },
        "frozen_model_sensitivity": frozen_sensitivity,
    }

    out_path = eval_dir / "phase7_external_audit.json"
    out_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    print(json.dumps(audit_report, indent=2))
    return audit_report


if __name__ == "__main__":
    run_audit()
