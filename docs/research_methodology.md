# Research Methodology & Reproducibility Guidelines

This document governs all ML, XAI, and RAG experiments conducted in `research/` and integrated into `backend/` for publication.

## 1. Anti-Leakage Principle (Prediction-Time Feature Constraint)

All task delay prediction and project risk models **must only use features available at prediction time** ($t_{\text{pred}}$):

- **Allowed features:** planned duration, planned start/due offsets, task priority, dependency count, assignee historical workload at $t_{\text{pred}}$, planned effort/story points, project phase/category, and checkpoint progress observed *up to* $t_{\text{pred}}$.
- **Prohibited features (target leakage):** `actual_end_date`, `actual_duration`, `actual_delay_days`, post-completion hours, post-hoc status labels (`completed_late`), or post-deadline retrospective notes.
- Training/validation splits must prevent group and temporal leakage (e.g., project-grouped or time-ordered splits where applicable).

## 2. Dataset Provenance: Synthetic vs. Real Datasets

- **Synthetic demonstration data** (`research/data/synthetic/`): Explicitly tagged `source_type="synthetic"` and generated via deterministic scripts with fixed random seeds (`seed=42`). Used strictly for pipeline validation, smoke testing, and UI demonstrations—**never** presented as real-world empirical evidence.
- **Real research datasets** (`research/data/external/`): Stored separately with documented citations, license/origin notes, preprocessing scripts, and SHA-256 checksums.

## 3. Non-Fabrication & Reproducible Reporting

- All reported numbers (`ROC-AUC`, `PR-AUC`, `F1`, `Brier Score`, calibration curves, `Recall@k`, `MRR`, `nDCG@k`, citation faithfulness) must come directly from executed scripts in `research/experiments/` and be archived in `research/evaluation/` with exact git commit, package versions, and random seed metadata.
- Baseline models (e.g., Logistic Regression, Random Forest; BM25-only, Dense-only) must be evaluated under identical splits and prompts as the proposed models (XGBoost; Hybrid RRF).

## 4. Tracked Pending Improvements

- See [docs/pending_tasks.md](pending_tasks.md) for documented Phase 4 model limitations (low accuracy, weak ROC-AUC discrimination, and high false-positive rate) and the completed v2 remediation comparison.

## 5. Phase 6 Audit: Prediction-Time Availability & Phase 7 Independent Evaluation Plan

- **Prediction-Time Feature Audit (`FEATURE_NAMES_V2`):**
  - Strictly excluded post-creation fields (`Time Spent`, `Remaining Estimate`, `Work Ratio`, `Resolved`, `Updated`, `Last Viewed`, `Resolution`, `Status`, `Log Work`, `Comment`, `Fix Version/s`, `Votes`, `Attachment`).
  - Causal historical features (`hist_proj_resolved_overrun_rate`, `hist_assignee_resolved_overrun_rate`) use a chronological min-heap gated strictly on `Resolved < current.Created`.
  - Caveat preserved: flat Jira CSVs reflect export-time values for mutable creation fields (`Priority`, `Assignee`, `Summary`, `Description`, `Outward issue link`), as field-level changelog timestamps are not included in the JOSSE raw CSVs.
- **Chronological Split Integrity & Phase 7 Independent Holdout Plan:**
  - During v1 → v2 development, the 2014–2019 JOSSE chronological Test split (`n = 608`) was evaluated twice (once in v1, once in v2) for transparent before-and-after reporting. Because that split has now been inspected, **it should no longer serve as an untouched final benchmark**.
  - **Phase 7 Independent Evaluation Protocol:** Before final research paper submission, evaluate the locked v2 pipeline (without any further hyperparameter or threshold changes) on an **independent, previously unseen Jira cohort** (e.g., post-2019 issues from Apache/Red Hat in The Public Jira Dataset or TAWOS issues containing `Original Estimate` and `Time Spent`) and an independent held-out multi-project RAG document set with external human annotations.
