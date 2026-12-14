# Phase 7: Independent Final Evaluation & Research Paper Artifacts

This document consolidates the **Phase 7 independent external ML evaluation, feature & retrieval ablation studies, literature gap analysis, system architecture diagrams, limitations, threats to validity, and reproducibility protocol** for the AI-Powered Project Management Copilot.

> **Scientific Integrity Policy:** Every metric reported below comes directly from executed scripts archived in [research/evaluation/](../research/evaluation/). Model hyperparameters, calibration maps, and classification thresholds were **frozen** from Phase 4 v2 (`LogisticRegression` selected on JOSSE validation) prior to Phase 7 evaluation—zero tuning was performed on the external test cohort. Live Gemini Q&A, citation, groundedness, hallucination, and unanswerable-trap evaluations were executed live using `GEMINI_API_KEY` (`gemini-3.5-flash-lite` with `gemini-flash-lite-latest` resilience fallback).

---

## 1. Base Paper & Literature Review: Research Gap & Novelty

### 1.1 Foundational Works & Verified Bibliography

| Study / Benchmark | Verified Reference / Identifier | Domain & Method | Dataset Scope & License | Key Limitation / Gap |
| :--- | :--- | :--- | :--- | :--- |
| **Alhamed & Storer (2022)** — *Evaluation of Context-Aware Language Models and Experts for Effort Estimation of Software Maintenance Issues*; **JOSSE Dataset** | Paper DOI: [`10.1109/ICSME55016.2022.00020`](https://doi.org/10.1109/ICSME55016.2022.00020) (ICSME 2022, pp. 129–138); Dataset DOI: [`10.5281/zenodo.7022735`](https://doi.org/10.5281/zenodo.7022735) (2022-08-25) | Context-aware transformer language models vs. human planning experts for effort estimation | Apache, JBoss, Spring Jira issues; Zenodo **CC-BY-4.0**, GitHub `ml-see/josse` **MIT** | Predicts task effort magnitude offline; does not calibrate binary **effort-overrun probability**, verify temporal causal assignee workload without target leakage, or integrate SHAP explanations with project governance documents. |
| **Choetkiertikul et al. (2019)** — *A Deep Learning Model for Estimating Story Points (Deep-SE)* | IEEE TSE, Vol. 45, No. 7, pp. 637–656; DOI: [`10.1109/TSE.2018.2792473`](https://doi.org/10.1109/TSE.2018.2792473) | End-to-end LSTM + Recurrent Highway Network (RHN) from raw issue text | 23,313 issues across 16 open-source Jira projects | Black-box deep neural text regression on story points; lacks game-theoretic local explanations (SHAP), probability calibration, and tabular historical workload signals. |
| **Tawosi et al. (2022)** — *TAWOS: A Versatile Dataset of Agile Open Source Software Projects* | MSR '22 (Vali Tawosi, Afnan Al-Subaihin, Rebecca Moussa, Federica Sarro); DOI: [`10.1145/3524842.3528029`](https://doi.org/10.1145/3524842.3528029) | Multi-purpose Agile issue repository mining (story points, prioritization, assignment) | >500,000 issues across 44 open-source Jira projects (Apache-2.0) | Designed primarily around Agile `Story_Point` estimation rather than hour-granular `Original Estimate` vs. `Time Spent` overrun alerting; benchmark dataset only without an interactive PM Copilot. |
| **Chen & Guestrin (2016)** — *XGBoost: A Scalable Tree Boosting System* | ACM SIGKDD '16; DOI: [`10.1145/2939672.2939785`](https://doi.org/10.1145/2939672.2939785) | Regularized gradient boosted decision trees | Tabular ML baseline/candidate | Predictive accuracy without native workflow integration, causal Jira feature engineering, or domain-shift validation across issue ecosystems. |
| **Lundberg & Lee (2017)** — *A Unified Approach to Interpreting Model Predictions* (SHAP) | NeurIPS 2017 (Scott M. Lundberg, Su-In Lee) | Cooperative game-theoretic additive feature attribution (`TreeExplainer`, `LinearExplainer`) | Model-agnostic / tree & linear XAI | Typically stops at static offline plots; rarely operationalizes local per-task SHAP drivers into automated PM mitigation playbooks paired with RAG evidence. |
| **Robertson & Zaragoza (2009)** — *The Probabilistic Relevance Framework: BM25 and Beyond* | *Foundations and Trends in Information Retrieval*, 2009; DOI: [`10.1561/1500000019`](https://doi.org/10.1561/1500000019) | Sparse lexical probabilistic scoring | General IR benchmark | Excels at exact identifiers and error codes but misses paraphrased/conceptual PM governance queries. |
| **Cormack, Clarke & Büttcher (2009)** — *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* | ACM SIGIR '09; DOI: [`10.1145/1571941.1572114`](https://doi.org/10.1145/1571941.1572114) | Unsupervised rank aggregation (`1 / (k + rank)`, `k = 60`) | TREC ad-hoc retrieval rankers | Score-scale-free fusion theory; empirical gain over pure semantic dense retrieval varies by corpus query mix (observed negatively in Phase 5 Expanded, positively in Phase 7). |
| **Lewis et al. (2020)** — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* | NeurIPS 2020 (Lewis, Perez, Piktus, Petroni, Karpukhin, Goyal, Küttler, Lewis, Yih, Rocktäschel, Riedel, Kiela) | Non-parametric dense retrieval + seq2seq generation | Knowledge-intensive NLP benchmarks | Standard RAG pipelines do not fuse structured tabular ML risk/SHAP predictions with page-cited project artifacts (`[filename, p.X]`). |

### 1.2 Research Gap & Proposed System Novelty

1. **Overrun Risk Calibration vs. Uncalibrated Point Regression:** Rather than predicting raw hours or story points as an uncalibrated black-box score, this work formulates prediction-time **effort overrun classification** (`Time Spent > Original Estimate`) with isotonic calibration, ECE measurement, and explicit separation from calendar **deadline slippage** (verified missing in `8,045 / 8,627` raw JOSSE rows (`93.3%`) and `542 / 560` external Apache Jira rows (`96.8%`)).
2. **Zero-Leakage Causal Feature Architecture & Frozen Temporal Generalization:** Instead of random K-fold splits or post-creation Jira fields (`Status`, `Resolution`, `Comments`, `Log Work`), we enforce strict causal ordering (`Resolved < current.Created` min-heap workload aggregation) and validate the **frozen** v2 pipeline on an unseen `2020–2026` Apache Jira cohort (`560` issues, `73` projects, zero overlap).
3. **Unified Explainable ML + Page-Cited Hybrid RAG Copilot:** Closes the gap between quantitative Jira risk modeling and qualitative project governance (SOWs, SLA addenda, architecture specs) by combining SHAP risk attributions, actionable corrective recommendations, and project-isolated BM25 + ChromaDB RRF RAG (`[filename, p.X]`).

---

## 2. Independent External Dataset Verification

Because the original `2014–2019` JOSSE chronological test split (`n = 608`) was inspected during v1 → v2 remediation, an independent, completely unseen external dataset was acquired via [fetch_external_apache_jira.py](../research/experiments/fetch_external_apache_jira.py):

- **Source:** Apache Software Foundation Public Jira REST API v2 (`https://issues.apache.org/jira/rest/api/2/search`)
- **Query Filter:** `created >= "2020-01-01" AND originalEstimate > 0 AND timespent >= 0 ORDER BY created ASC`
- **Manifest & Provenance:** [research/evaluation/external_apache_manifest.json](../research/evaluation/external_apache_manifest.json)
- **SHA-256 Checksum:** `2fa5ee6e9cdbde74c17367eb61aa51c9e50c2f126263bed931953f9825fe4123`
- **Sample Size & Breadth:** **560** clean issues spanning **73** Apache projects (top projects: `HUDI`: 115, `NIFI`: 53, `IGNITE`: 49, `BEAM`: 44, `AVRO`: 42, `ARROW`: 33, `CELEBORN`: 18, `ZOOKEEPER`: 16)
- **Date Range (UTC):** `2020-01-03T15:42:08+00:00` to `2026-09-19T09:11:19+00:00`
- **Overlap & Deduplication Audit:** `josse_overlap_removed: 0`, `duplicates_removed: 0`, `zero_overlap_with_josse_verified: true`
- **Missingness & Target Distribution:**
  - `missing_due_date_rows`: `542 / 560` (`96.79%` — confirming effort overrun remains the only viable objective label across live Jira ecosystems)
  - `missing_assignee_rows`: `145` (`25.89%`)
  - `missing_resolved_rows`: `87` (`15.54%`)
  - `missing_description_rows`: `38` (`6.79%`)
  - `missing_priority_rows`: `0` (`0.00%`)
  - **Class Balance:** `438` within estimate (`78.21%`) vs. `122` effort overrun (`21.79%`)
- **Governance & Licensing Note:** While Apache Software Foundation code and patches are published under the **Apache License 2.0**, `issues.apache.org/jira` is a hosted Atlassian Jira instance governed by ASF Infrastructure/Privacy Policies and Contributor License Agreements without a standalone OSI open-data dataset license file (unlike JOSSE's explicit `CC-BY-4.0` / `MIT` licensing).

### 2.1 Deep External Integrity Audit: Unresolved Issues, Right-Censoring & Changelog Mutability

To verify construct validity before paper preparation, [audit_phase7_external_integrity.py](../research/experiments/audit_phase7_external_integrity.py) queried live Apache Jira REST changelogs (`?expand=changelog`) for all `560 / 560` external issues (`missing_from_live_api: 0`). Results are archived in [phase7_external_audit.json](../research/evaluation/phase7_external_audit.json):

1. **Unresolved Issues & Incomplete (Right-Censored) Effort Labels:**
   - `473 / 560` (`84.46%`) issues were **Resolved** (`Resolved`: 293, `Closed`: 176, `Fixed`: 417, `Done`: 16, etc.) and **`87 / 560` (`15.54%`) remained Unresolved** (`Open`: 67, `Patch Available`: 11, `Triage Needed`: 6, `In Progress`: 6, `Reopened`: 1).
   - Although `timespent_zero_total = 0`, **`79 / 87` unresolved issues** (`90.8%` of unresolved tasks) have `time_spent <= original_estimate` and thus receive negative (`0`, within-estimate) labels strictly due to **right-censoring** (`overrun_rate = 0.0920` in unresolved tasks vs. `0.2410` in resolved tasks).
2. **Post-Creation Mutability via Live Jira Changelogs:**
   - **`459 / 560` issues (`81.96%`)** had at least one prediction-time feature edited *after* `created`:
     - `assignee`: `331` (`59.11%`)
     - `description`: `184` (`32.86%`)
     - **`timeoriginalestimate` (target denominator & top feature): `124` (`22.14%`)**
     - `link`: `122` (`21.79%`)
     - `summary`: `110` (`19.64%`)
     - `priority`: `99` (`17.68%`)
     - `issuetype`: `62` (`11.07%`)
3. **Sensitivity Evaluation Without Model Retuning (Production `LogisticRegression v2` Kept Unchanged):**

| External Sub-Cohort | `n` (`+` Overrun Rate) | LR ROC / PR / F1 | RF ROC / PR / F1 | XGB ROC / PR / F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Full External Cohort** | 560 (`21.79%`) | 0.6238 / 0.2846 / 0.3432 | 0.7002 / 0.3245 / 0.4297 | 0.7550 / 0.3755 / 0.5207 |
| **Resolved Only (`resolved & timespent > 0`)** | 473 (`24.10%`) | 0.6293 / 0.3135 / 0.3668 | 0.6918 / 0.3455 / 0.4490 | 0.7499 / 0.4009 / 0.5395 |
| **Resolved + Unmodified `Original Estimate`** | 366 (`24.86%`) | **0.6520 / 0.3461 / 0.3679** | **0.7189 / 0.3881 / 0.4755** | **0.7885 / 0.4650 / 0.5917** |

Removing right-censored unresolved issues and post-creation edited original estimates improves every frozen model cleanly (`LogisticRegression` PR-AUC `0.2846 -> 0.3461`, `XGBoost` ROC-AUC `0.7550 -> 0.7885`, PR-AUC `0.3755 -> 0.4650`), proving that external performance was conservatively **dampened**—not inflated—by label censoring and estimate revision noise. Per governance rules, the deployed production bundle (`LogisticRegression v2`) was **not** changed based on external test metrics.

---

## 3. Publication-Ready Evaluation Tables

### Table 1: Longitudinal ML Progression (JOSSE v1 -> JOSSE v2 -> Frozen External Post-2020 Apache Jira)

Source files: [phase4_metrics.json](../research/evaluation/phase4_metrics.json), [phase4_improved_metrics.json](../research/evaluation/phase4_improved_metrics.json), [phase7_external_ml_metrics.json](../research/evaluation/phase7_external_ml_metrics.json).

| Evaluation Cohort | Model / Baseline | Thresh | Acc | Prec | Rec | Spec | FPR | F1 | ROC-AUC | PR-AUC | Brier | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **JOSSE Holdout v1** (`n=608`) | Random Forest (v1) | 0.50 | 0.3092 | — | — | — | — | 0.4150 | 0.5306 | 0.3191 | — | — |
| **JOSSE Holdout v2** (`n=608`) | DummyMajority (Baseline) | 0.50 | 0.7303 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2697 | — | — |
| **JOSSE Holdout v2** (`n=608`) | PlannedHoursBaseline | — | 0.6760 | — | — | — | — | — | 0.4493 | 0.2451 | — | — |
| **JOSSE Holdout v2** (`n=608`) | **Logistic Regression v2** *(val-selected)* | 0.23 | 0.4211 | 0.2864 | 0.7683 | 0.2928 | 0.7072 | 0.4172 | **0.6138** | **0.4220** | 0.1880 | — |
| **JOSSE Holdout v2** (`n=608`) | Random Forest v2 (Isotonic) | — | 0.4622 | — | — | — | 0.6509 | 0.4352 | 0.6030 | 0.3318 | — | — |
| **JOSSE Holdout v2** (`n=608`) | XGBoost v2 (Isotonic) | — | 0.5806 | — | — | — | 0.4144 | 0.4218 | 0.5795 | 0.3202 | — | — |
| **External Apache** (`n=560`) | DummyMajority (Baseline) | 0.50 | 0.7821 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2179 | 0.2179 | 0.2179 |
| **External Apache** (`n=560`) | DummyStratified (Baseline) | 0.50 | 0.6375 | 0.2168 | 0.2541 | 0.7443 | 0.2557 | 0.2340 | 0.4992 | 0.2176 | 0.3625 | 0.3625 |
| **External Apache** (`n=560`) | PlannedHoursBaseline | 0.24 | 0.5196 | 0.0132 | 0.0164 | 0.6598 | 0.3402 | 0.0147 | 0.1220 | 0.1370 | 0.1743 | 0.0177 |
| **External Apache** (`n=560`) | **Logistic Regression v2** *(frozen prod)* | 0.23 | 0.6036 | 0.2685 | 0.4754 | 0.6393 | 0.3607 | 0.3432 | 0.6238 | 0.2846 | 0.1649 | **0.0073** |
| **External Apache** (`n=560`) | **Random Forest v2** *(frozen)* | 0.22 | 0.6018 | 0.3123 | 0.6885 | 0.5776 | 0.4224 | 0.4297 | 0.7002 | 0.3245 | 0.1640 | 0.0324 |
| **External Apache** (`n=560`) | **XGBoost v2** *(frozen)* | 0.24 | **0.7107** | **0.4074** | **0.7213** | **0.7078** | **0.2922** | **0.5207** | **0.7550** | **0.3755** | **0.1613** | 0.0665 |

**External Empirical Insights:**
- Every trained model outperformed all three baselines on ROC-AUC and PR-AUC (`PlannedHoursBaseline` inverted to `0.1220` ROC-AUC on external data because larger estimates received higher planning scrutiny).
- **Ecosystem-Shift Sensitivity:** Frozen `LogisticRegression v2` retained near-identical discrimination (`0.6138 -> 0.6238` ROC-AUC) and exceptional calibration (`ECE = 0.0073`), while frozen **non-linear tree ensembles (`XGBoost v2`: `0.7550` ROC-AUC, `0.5207` F1, `0.2922` FPR)** transferred much better to the external Apache cohort (`2020–2026`) than they had on JOSSE's cross-ecosystem Spring/JBoss test split. Under our frozen-model protocol, `LogisticRegression v2` remains archived as the production selection from JOSSE validation, while the cross-ecosystem transfer gap is highlighted for future domain-adaptive model selection.

---

### Table 2: Feature Group Ablation Study (Retrained Identically on JOSSE Train, Evaluated on JOSSE Val & External Apache)

| Ablation Configuration | Features | LR (JOSSE Val ROC / PR) | LR (Ext ROC / PR) | RF (JOSSE Val ROC / PR) | RF (Ext ROC / PR) | XGB (JOSSE Val ROC / PR) | XGB (Ext ROC / PR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Metadata_Only` | 12 | 0.5616 / 0.2643 | 0.5235 / 0.2284 | 0.5085 / 0.2464 | 0.5275 / 0.2192 | 0.5302 / 0.2689 | 0.5685 / 0.3208 |
| `2_Metadata_Plus_NLP` | 16 | 0.5583 / 0.2671 | 0.5583 / 0.2432 | 0.5061 / 0.2368 | 0.6126 / 0.2653 | 0.5105 / 0.2340 | 0.5800 / 0.2792 |
| `3_Metadata_Plus_History` | 18 | **0.6680 / 0.4102** | 0.6118 / 0.2771 | **0.6245** / 0.3587 | **0.7330 / 0.3465** | **0.5976** / 0.3216 | 0.7401 / **0.3843** |
| `4_Full_v2_NLP_Plus_History` | 22 | 0.6613 / 0.3975 | **0.6238 / 0.2846** | 0.6233 / **0.3654** | 0.7002 / 0.3245 | 0.5967 / **0.3229** | **0.7550** / 0.3755 |

**Ablation Takeaways:**
1. **Causal Historical Workload Features (`Group 3`)** yield the largest single jump across all models (`+0.106` ROC-AUC on JOSSE Val LR; `+0.172` ROC-AUC on External XGBoost).
2. **Prediction-Time NLP Features (`Group 2` / `Group 4`)** provide consistent external generalization boosts for `LogisticRegression` (`0.6118 -> 0.6238`) and `XGBoost` (`0.7401 -> 0.7550` ROC-AUC), whereas causal history alone is slightly stronger on cross-project JOSSE validation.

---

### Table 3: Top External SHAP Feature Attributions (`LogisticRegression v2`, `n = 560`)

| Rank | Feature Identifier | Human-Readable Label | Mean `\|SHAP\|` | Feature Group |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `planned_hours` | Planned Effort (Hours) | `0.28529` | Metadata |
| 2 | `hist_assignee_open_load_30d` | Assignee 30d Open Load | `0.14000` | Causal History |
| 3 | `log_planned_hours` | Log Planned Effort | `0.11004` | Metadata |
| 4 | `planned_hours_vs_proj_ratio` | Planned Hours vs Project Baseline | `0.10214` | Causal History |
| 5 | `description_char_len` | Description Length (Chars) | `0.08974` | Metadata |
| 6 | `created_dayofweek` | Created Day of Week (0–6) | `0.06760` | Metadata |
| 7 | `hist_proj_open_load_30d` | Project 30d Open Load | `0.06448` | Causal History |
| 8 | `hist_proj_resolved_overrun_rate` | Project Historical Overrun Rate | `0.05452` | Causal History |
| 9 | `nlp_uncertainty_count` | NLP Scope/Complexity Cues | `0.05071` | Prediction-Time NLP |
| 10 | `description_word_count` | Description Word Count | `0.04772` | Metadata |

---

### Table 4: Cross-Benchmark RAG Retrieval & Latency Evaluation (Phase 5 & Phase 7)

Source files: [phase5_rag_metrics.json](../research/evaluation/phase5_rag_metrics.json), [phase5_rag_expanded_metrics.json](../research/evaluation/phase5_rag_expanded_metrics.json), [phase7_rag_metrics.json](../research/evaluation/phase7_rag_metrics.json).

| Benchmark Suite | Retriever Mode | MRR | nDCG@5 | R@1 | R@3 | R@5 | P@1 | P@3 | Mean Lat (ms) | p95 Lat (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 5 Initial** (4 docs, 12q) | BM25 | 0.9583 | — | 0.9167 | 1.0000 | 1.0000 | 0.9167 | 0.3333 | — | — |
| **Phase 5 Initial** (4 docs, 12q) | Semantic | 0.9583 | — | 0.9167 | 1.0000 | 1.0000 | 0.9167 | 0.3333 | — | — |
| **Phase 5 Initial** (4 docs, 12q) | Hybrid RRF (`k=60`) | **1.0000** | — | **1.0000** | 1.0000 | 1.0000 | **1.0000** | 0.3333 | — | — |
| **Phase 5 Expanded** (8 docs, 30q) | BM25 | 0.8875 | 0.8637 | 0.7167 | 0.8667 | 0.8833 | 0.8667 | 0.3778 | — | — |
| **Phase 5 Expanded** (8 docs, 30q) | **Semantic** *(winner)* | **0.9778** | **0.9654** | **0.8167** | **0.9667** | **0.9833** | **0.9667** | **0.4111** | — | — |
| **Phase 5 Expanded** (8 docs, 30q) | Hybrid RRF (`k=60`) | 0.9556 | 0.9374 | 0.7833 | 0.9333 | 0.9500 | 0.9333 | 0.4000 | — | — |
| **Phase 7 Independent** (8 docs, 24q + 4 traps) | BM25 | 0.9365 | 0.9290 | 0.7500 | 0.9375 | 0.9583 | 0.9167 | 0.4167 | **0.74** | **1.53** |
| **Phase 7 Independent** (8 docs, 24q + 4 traps) | Semantic | 0.9514 | 0.9583 | 0.7708 | 0.9583 | 1.0000 | 0.9167 | 0.4166 | 307.29 | 340.71 |
| **Phase 7 Independent** (8 docs, 24q + 4 traps) | **Hybrid RRF** (`k=60`) *(winner)* | **0.9722** | **0.9725** | **0.7917** | **1.0000** | **1.0000** | **0.9583** | **0.4444** | 300.42 | 336.99 |

- **RRF Smoothing Parameter (`k`) Sensitivity (Phase 7):** Evaluating `k ∈ {10, 30, 60, 100}` yielded identical `MRR = 0.9722` and `nDCG@5 = 0.9725`, demonstrating stability across smoothing values on medium-sized project corpora.
- **Retrieval Synthesis:** Semantic search excels when vocabulary mismatches dominate (`Phase 5 Expanded`: `0.9778` vs. `0.9556`), whereas **Hybrid RRF wins when both exact identifiers/codes (`P7-01`–`P7-08`) and multi-document evidence synthesis (`P7-17`–`P7-24`) coexist (`Phase 7`: `0.9722` MRR, `1.0000` R@3)**, at the cost of `~300 ms` vector embedding latency versus sub-millisecond (`0.74 ms`) BM25.

### Table 5: Live Gemini RAG Question Answering Evaluation (Phase 7, `n = 28`)

Executed live via [evaluate_phase7_rag.py](../research/experiments/evaluate_phase7_rag.py) over Hybrid RRF top-5 evidence (`top-4` distractor context for traps) using `gemini-3.5-flash-lite` (with automatic `gemini-flash-lite-latest` fallback during transient `503 ServerError` spikes on 3 calls):

| Metric | Scope (`n`) | Observed Result | Notes |
| :--- | :---: | :---: | :--- |
| **Live Gemini API Completion** | All queries (`28`) | **1.0000** (`28/28`) | Zero extractive fallbacks needed after multi-model resilience. |
| **Answer Correctness** | Answerable (`24`) | **1.0000** (`24/24`) | Matched 100% of gold factual assertions across lexical, semantic, multi-evidence queries. |
| **Citation Format Validity (`[filename, p.X]`)** | Answerable (`24`) | **1.0000** (`24/24`) | Strict `[filename, p.X]` inline format preserved. |
| **Citation Precision (Retrieved Match)** | Answerable (`24`) | **1.0000** | Zero fabricated filenames or incorrect page numbers. |
| **Gold Evidence Citation Recall** | Answerable (`24`) | **1.0000** | Every ground-truth relevant page cited inline. |
| **Context Groundedness Rate** | Answerable (`24`) | **1.0000** (`24/24`) | Zero ungrounded numeric claims outside context/query. |
| **Unanswerable Refusal Handling** | Traps (`4`) | **1.0000** (`4/4`) | Cleanly refused `TRAP-01`–`TRAP-04` despite top-4 distractor chunks. |
| **Overall Hallucination Rate** | Combined (`28`) | **0.0000** (`0/28`) | `0.0000` across both answerable queries and negative traps. |
| **End-to-End Gemini Response Latency** | Combined (`28`) | **5,932.94 ms** mean | Median `7,691.37 ms`; p95 `10,890.74 ms` (includes transient `503` retries on 3 calls). |

> **Engineering Finding on Model Deprecation & Resilience:** During initial live testing, `gemini-2.5-flash` returned `404 NOT_FOUND` (deprecated for new keys), and `gemini-3.5-flash-lite` intermittently raised transient `503 UNAVAILABLE` spikes. Updating `DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"` with automatic fallback to `gemini-flash-lite-latest` in `backend/app/rag/qa_service.py` raised live completion to `28/28` (`100%`).

---

## 4. End-to-End Architecture & Paper Visual Artifacts

```mermaid
flowchart LR
    subgraph Data["Data & Provenance"]
        J["JOSSE CSVs (4,048 clean issues)\n2002–2019 | Zenodo 7022735"]
        EXT["Apache ASF Jira API (560 issues)\n2020–2026 | Zero Overlap"]
        PDF["Project PDFs\n(pypdf Page-Aware Chunker)"]
    end

    subgraph FeaturePipeline["Zero-Leakage Pipeline (app/ml/features.py)"]
        M["12 Prediction-Time Metadata"]
        N["4 Prediction-Time NLP Cues"]
        H["6 Causal History Min-Heap\n(Resolved < Current.Created)"]
    end

    subgraph Models["ML + XAI + Hybrid RAG"]
        LR["Calibrated LR / RF / XGBoost\n(Frozen v2 Bundle)"]
        SHAP["SHAP Attribution + Mitigation"]
        BM25["BM25Okapi (0.74 ms)"]
        CHR["ChromaDB ONNX (307 ms)"]
        RRF["Reciprocal Rank Fusion (k=60)"]
        LLM["Gemini 3.5 Flash-Lite QA\n(5.93s mean | +Fallback)"]
    end

    subgraph Copilot["Operational FastAPI + React App"]
        API["Project-Isolated Copilot API\nAnalytics, Gantt, PDF/CSV Export"]
    end

    J --> FeaturePipeline --> LR --> SHAP --> API
    EXT -.->|"Frozen Phase 7 Test"| LR
    PDF --> BM25 --> RRF --> LLM --> API
    PDF --> CHR --> RRF
```

### Generated Publication Figures (`research/paper_artifacts/`)

- **Phase 4 v1 & v2 Development Artifacts:** `confusion_matrices.png`, `roc_curves.png`, `pr_curves.png`, `shap_global_importance.png`, `shap_beeswarm.png`, `shap_local_example.png`, `improved_before_after.png`, `improved_confusion_matrices.png`, `improved_roc_curves.png`, `improved_pr_curves.png`, `improved_calibration_curves.png`, `improved_shap_global.png`, `improved_shap_beeswarm.png`.
- **Phase 5 & 7 RAG Artifacts:** `rag_ablation_comparison.png`, `rag_expanded_ablation.png`, `phase7_rag_independent.png`.
- **Phase 7 Frozen External ML & Ablation Artifacts:**
  - `phase7_external_confusion_matrices.png`
  - `phase7_external_roc_curves.png`
  - `phase7_external_pr_curves.png`
  - `phase7_external_calibration.png`
  - `phase7_external_shap_global.png`
  - `phase7_external_shap_beeswarm.png`
  - `phase7_ml_ablation.png`
  - `phase7_external_audit.png` (post-creation mutability rates & censoring sensitivity)

### RAG Benchmark Annotation Provenance & Independence Clarification

- **Topical & Lexical Independence:** The Phase 7 corpus ([phase7_independent_corpus_qrels.json](../research/data/rag_benchmark/phase7_independent_corpus_qrels.json): 8 documents across Distributed Systems, MongoDB Indexing, CI/CD Canary, GDPR Privacy, Agile Velocity, Kubernetes HPA/PDB, Incident Response, and OAuth2 Rate Limiting; 24 queries + 4 unanswerable traps) has **zero overlap** in documents, vocabulary, or questions with the Phase 5 development benchmarks (`12` and `30` queries).
- **Important Methodological Limitation (Author-Curated vs. Third-Party Annotators):** Both the Phase 7 passages and relevance mappings (`qrels`) were authored internally within [evaluate_phase7_rag.py](../research/experiments/evaluate_phase7_rag.py) during evaluation rather than collected from third-party enterprise PDFs annotated by independent external human judges. Furthermore, the Phase 5 Expanded benchmark showed Semantic (`0.9778` MRR) outperforming Hybrid RRF (`0.9556` MRR), whereas Phase 7 showed Hybrid RRF (`0.9722` MRR) winning—both positive and negative comparative results are preserved verbatim without selective reporting.

---

## 5. Limitations & Threats to Validity

1. **Internal & Construct Validity (Post-Creation Mutability & Right-Censoring):** While JOSSE raw CSVs omit field-level changelogs, our live Jira REST changelog audit across all `560` external Apache issues proved that **`81.96%` (`459 / 560`)** had at least one exported feature modified after creation (`assignee: 59.11%`, `description: 32.86%`, `timeoriginalestimate: 22.14%`, `link: 21.79%`, `summary: 19.64%`, `priority: 17.68%`, `issuetype: 11.07%`), and **`15.54%` (`87 / 560`) remained unresolved** (`79 / 87` right-censored as within-estimate). Sensitivity checks on the strictly uncensored + unmodified-estimate subset (`n = 366`) actually *improved* every frozen model (`LogisticRegression` ROC-AUC `0.6238 -> 0.6520`, `XGBoost` ROC-AUC `0.7550 -> 0.7885`), confirming label censoring and revision noise conservatively depressed external scores rather than inflating them.
2. **Construct Validity (Effort Overrun vs. Calendar Slippage):** Because `Due Date` is absent in `8,045 / 8,627` raw JOSSE rows (`93.3%`) and `542 / 560` external Apache issues (`96.8%`), our models predict **effort overrun** (`Time Spent > Original Estimate`) rather than missed calendar deadlines. UI badges and PDF exports explicitly communicate this distinction.
3. **External Validity (Open-Source Bias & Ecosystem Shift):** Findings come from Apache, JBoss, and Spring open-source repositories where developers voluntarily log estimates and work hours (`originalEstimate > 0`). Commercial enterprise Jira boards may exhibit different estimation cultures and base rates. Moreover, `LogisticRegression v2` (selected on cross-ecosystem JOSSE validation) underperformed frozen `XGBoost v2` (`0.6238` vs. `0.7550` ROC-AUC) on homogeneous Apache `2020–2026` issues, highlighting domain-shift variance in model selection.
4. **RAG Benchmark Scope & Author-Curated Annotations:** While Phase 7 documents (`8`), pages (`24`), and queries (`24` answerable + `4` traps) have zero overlap with Phase 5, they are **internal author-curated engineering documents and gold annotations** rather than confidential enterprise contracts or independent third-party human evaluations. Live Gemini Q&A succeeded on `28/28` queries (`5.93s` mean latency), though external API traffic experienced intermittent `503 ServerError` spikes requiring multi-model fallback.

---

## 6. Reproducibility Protocol

Verified runtime versions (`backend/.venv`, Python `3.12.16` on macOS `x86_64` with user-local `libomp.dylib`):
`scikit-learn==1.9.1`, `xgboost==3.4.1`, `shap==0.54.1`, `chromadb==1.5.9`, `fastapi==0.165.2`, `pypdf==6.21.4`.

```bash
cd /Users/manogna/Desktop/Project-Management-Copilot

# 1. Phase 4 JOSSE baseline & improved v2 training (writes bundles + metrics)
backend/.venv/bin/python research/experiments/download_josse.py
backend/.venv/bin/python research/experiments/train_josse_models.py
backend/.venv/bin/python research/experiments/diagnose_phase4.py
backend/.venv/bin/python research/experiments/train_josse_v2.py

# 2. Phase 7 external unseen Apache Jira fetch, frozen evaluation, ablation & changelog audit
backend/.venv/bin/python research/experiments/fetch_external_apache_jira.py
backend/.venv/bin/python research/experiments/evaluate_phase7_external.py
backend/.venv/bin/python research/experiments/audit_phase7_external_integrity.py
backend/.venv/bin/python research/experiments/plot_phase7_audit.py

# 3. Phase 5 & Phase 7 RAG benchmarks (configure GEMINI_API_KEY in .env to run live Q&A audit)
backend/.venv/bin/python research/experiments/evaluate_rag.py
backend/.venv/bin/python research/experiments/evaluate_rag_expanded.py
backend/.venv/bin/python research/experiments/evaluate_phase7_rag.py

# 4. Application test suites
backend/.venv/bin/pytest -v
cd frontend && npm test && npm run build
```
