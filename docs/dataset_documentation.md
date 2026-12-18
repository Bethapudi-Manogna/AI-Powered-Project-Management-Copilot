# Dataset Documentation — JOSSE Jira Effort Overrun Benchmark

## 1. Source, License, and Citation

- **Dataset Name:** JOSSE (JIRA Open-Source Software Effort Dataset) — Raw Jira CSV Exports
- **Official Repository:** https://github.com/ml-see/josse (**MIT License**)
- **Zenodo Archive:** https://doi.org/10.5281/zenodo.7022735 (**CC-BY-4.0**)
- **Primary Citation:**
  > Alhamed, M., & Storer, T. (2022). *JOSSE: A Software Development Effort Dataset Annotated with Expert Estimates*. Zenodo / Empirical Software Engineering. DOI: `10.5281/zenodo.7022735`.
- **Reproducible Download Script:** `research/experiments/download_josse.py`
- **SHA-256 File Manifest:** `research/evaluation/josse_manifest.json` (10 CSV shards across Spring, JBoss, and Apache Software Foundation Jira trackers).

---

## 2. Why Effort Overrun vs. Calendar Deadline Delay?

Empirical audit of the 8,627 raw Jira issues in the downloaded JOSSE CSVs confirmed:
- **`Due Date` is missing in 8,045 / 8,627 rows (93.25% missing)** across the inspected Spring, JBoss, and Apache ASF exports.
- **`Original Estimate` (planned effort in seconds) and `Time Spent` (actual logged effort in seconds)** are jointly populated (`Original Estimate > 0`, `Time Spent >= 0`) across **4,048 deduplicated issues**.

Accordingly, the Phase 4 ML model explicitly predicts **Effort Overrun Risk**:
$$\text{is\_effort\_overrun} = \mathbb{I}(\text{Time Spent} > \text{Original Estimate})$$

In the live PM Copilot application, **ML Effort Overrun Risk** is presented separately from **Calendar Deadline Overdue Status** (`deadline < today` and `status != "completed"`).

---

## 3. Dataset Audit (Observed Values)

From `research/evaluation/phase4_metrics.json`:
- **Total raw rows across 10 CSV files:** `8,627`
- **Missing `Original Estimate`:** `4,264` | **Non-positive `Original Estimate`:** `314`
- **Missing `Time Spent`:** `0` | **Missing `Created` timestamp:** `0` | **Missing `Priority`:** `0`
- **Missing `Assignee`:** `323` | **Missing `Description`:** `1,280`
- **Labeled rows before deduplication:** `4,049`
- **Duplicate `Issue key` removed:** `0` | **Duplicate content fingerprints removed:** `1`
- **Final clean dataset size:** **`4,048` unique Jira issues** (2004-05-13 to 2019-12-06 UTC)
  - **JBoss:** `2,123` issues (`25.39%` overrun rate)
  - **Spring:** `1,006` issues (`18.69%` overrun rate)
  - **Apache ASF:** `919` issues (`25.57%` overrun rate)
- **Overall Class Distribution:**
  - Class `0` (Within Estimate): `3,086` (`76.24%`)
  - Class `1` (Effort Overrun): `962` (`23.76%`)

---

## 4. Prediction-Time Feature Verification & Anti-Leakage Audit

### Included Features (12 features shared 1:1 with PM Copilot application)
1. `planned_hours` (`Original Estimate / 3600` ↔ app `planned_hours`)
2. `log_planned_hours` (`log1p(planned_hours)`)
3. `priority_level` (ordinal `1..4`: `low/minor=1`, `medium/major=2`, `high/critical=3`, `blocker/urgent=4`)
4. `dependency_count` (count of outward dependency/blocker issue links ↔ app `len(dependencies)`)
5. `title_char_len`, `title_word_count` (`Summary` ↔ app `title`)
6. `description_char_len`, `description_word_count`, `has_description` (`Description` ↔ app `description`)
7. `has_assignee` (binary ↔ app `assignee != "Unassigned"`)
8. `created_dayofweek`, `created_month` (`Created` UTC timestamp ↔ app `start_date` or `created_at`)

### Explicitly Excluded Post-Creation / Leaking Columns
`Time Spent`, `Σ Time Spent`, `Remaining Estimate`, `Work Ratio`, `Resolved`, `Updated`, `Last Viewed`, `Resolution`, `Status`, `Log Work`, `Comment`, `Fix Version/s`, `Votes`, `Attachment`, `Custom field (Days since last comment)`, `Custom field (First Response Date)`, `Custom field (Last commented by a User)`, `Custom field (Last updater)`, `Custom field (Actual Story Points)`, `Custom field (Pull Request URL)`.

### Methodological Caveat
Static Jira CSV exports record field values at export time without per-field changelog timestamps. While post-execution columns above are strictly excluded, fields such as `Priority`, `Assignee`, `Description`, or outward dependency links can occasionally be edited after initial issue creation.

---

## 5. Chronological Split & macOS `libomp` Compatibility Note

- **Chronological Split (ordered by `Created` UTC):**
  - **Train (70%):** `2,833` rows (`2004-05-13` → `2011-09-21`, overrun rate `23.23%`)
  - **Validation (15%):** `607` rows (`2011-09-22` → `2014-01-06`, overrun rate `23.06%`)
  - **Test (15%):** `608` rows (`2014-01-09` → `2019-12-06`, overrun rate `26.97%`)
  - Programmatic assertions verified zero timestamp inversions and zero `Issue key` overlap across splits.
- **Intel macOS XGBoost `libomp` Workaround:**
  - `xgboost==3.4.1` on `macosx_x86_64` requires OpenMP (`libomp.dylib` exporting `___kmpc_dispatch_deinit`).
  - With user approval, `libomp.dylib` from conda-forge `llvm-openmp 23.1.7` (`osx-64`) was placed in the user-local `uv` Python 3.12 library folder (`/Users/manogna/.local/share/uv/python/cpython-3.12.16-macos-x86_64-none/lib/libomp.dylib`), avoiding system Python modification or Homebrew installation. Verified zero runtime conflicts across `scikit-learn`, `xgboost`, and `shap`.
