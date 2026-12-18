# Pending & Completed Research Tasks

## [COMPLETED] Phase 4 Model Performance & Calibration Improvement (v2)

- **Status:** Completed and verified on untouched chronological holdout test split (`n = 608`, `26.97%` positive class).
- **Original Baseline (`research/evaluation/phase4_metrics.json`, `RandomForest v1`):**
  - `ROC-AUC = 0.5306`, `PR-AUC = 0.3191`, `Accuracy = 0.3092`, `F1 = 0.4150`, `Specificity = 0.0878`, `FPR = 0.9122` (`405` false positives out of `444` negatives).
- **Root Causes Diagnosed (`research/evaluation/phase4_diagnostic.json`):**
  1. Strong chronological ecosystem shift (`Spring` dropped from `31.56%` in Train to `2.63%` in Test while `JBoss` rose from `42.25%` to `81.74%`), shifting mean `planned_hours` (`11.02h → 18.28h`, `SMD = +0.3018`).
  2. Original 12 metadata-only features had weak correlation (`|r| <= 0.0426`), and threshold tuning pushed operating threshold to `0.20` on uncalibrated probabilities.
- **Improvements Applied (`research/experiments/train_josse_v2.py`):**
  1. Prediction-time NLP cues (`nlp_uncertainty_count`, `nlp_has_code_trace`, `nlp_question_count`) + Train-only out-of-fold TF-IDF lexical risk score (`nlp_tfidf_risk_score`).
  2. Strictly causal historical workload & velocity features (`hist_proj_open_load_30d`, `hist_assignee_open_load_30d`, `hist_proj_resolved_overrun_rate`, `hist_assignee_resolved_overrun_rate` gated on `Resolved < Created`, `planned_hours_vs_proj_ratio`, `hist_proj_prior_count_log`).
  3. Isotonic probability calibration + Validation specificity-constrained threshold selection (`Specificity >= 0.60`).
- **Improved Holdout Test Results (`research/evaluation/phase4_improved_metrics.json`):**
  - **Selected Winner (`LogisticRegression v2`):** `ROC-AUC = 0.6138` (+0.0832), `PR-AUC = 0.4220` (+0.1029), `Accuracy = 0.4211` (+0.1119), `Specificity = 0.2928`, `FPR = 0.7072` (`91` fewer false positives), `Brier = 0.1880`.
  - **Random Forest (v2, Isotonic):** `ROC-AUC = 0.6030`, `PR-AUC = 0.3318`, `Accuracy = 0.4622`, `F1 = 0.4352`, `FPR = 0.6509`.
  - **XGBoost (v2, Isotonic):** `ROC-AUC = 0.5795`, `PR-AUC = 0.3202`, `Accuracy = 0.5806`, `F1 = 0.4218`, `FPR = 0.4144`.
- **Remaining Research Note for Phase 6 / Publication:**
  - While ROC-AUC and PR-AUC improved substantially over v1 and all simple baselines (`DummyMajority`, `DummyStratified`, `PlannedHoursBaseline`), cross-ecosystem shift (`2004–2011` Train → `2014–2019` Test) remains challenging, motivating domain-adaptive thresholding or project-stratified evaluation in future work.
