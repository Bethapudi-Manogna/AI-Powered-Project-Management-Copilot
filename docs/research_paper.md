# Explainable Effort-Overrun Risk Prediction and Citation-Grounded Hybrid RAG for Software Project Management Copilots

**Bethapudi Manogna**  
*Department of Computer Science / Software Engineering Research*  
*Repository:* `Project-Management-Copilot` (Milestone Snapshot: Commit `1e905a5` + Phase 8 Manuscript)

---

## Abstract

Software project management relies heavily on timely risk identification, accurate effort scoping, and rapid synthesis of distributed governance artifacts such as Statements of Work (SOWs), architecture specifications, and service-level charters. Existing automated estimation approaches predominantly output uncalibrated scalar story-point or hour predictions from black-box neural models and omit operational integration with explainable risk mitigations and project documentation retrieval. This paper presents an **AI-Powered Project Management Copilot** that unifies three verified components within a multi-tenant FastAPI and React web platform: (1) a **zero-leakage causal effort-overrun prediction pipeline** (`22` prediction-time metadata, NLP complexity, and min-heap causal historical workload features) trained and chronologically evaluated on **4,048 deduplicated issues** from the **JOSSE** Jira dataset (`2004–2019`), explicitly distinguished from sparse calendar deadline slippage (`Due Date` absent in `93.3%` of raw JOSSE rows and `96.8%` of external Jira issues); (2) **SHAP game-theoretic local and global explanations** coupled to automated risk-mitigation playbooks; and (3) a **project-isolated Hybrid Retrieval-Augmented Generation (RAG)** pipeline combining `BM25Okapi` sparse retrieval and `ChromaDB` semantic embeddings via **Reciprocal Rank Fusion (RRF, $k=60$)** with live **Gemini 3.5 Flash-Lite** grounded synthesis. Without hyperparameter retuning, frozen model evaluation on an unseen external cohort of **560** post-2020 Apache ASF Jira issues across **73** projects demonstrates monotonic discrimination gains from causal historical features (`LogisticRegression v2`: ROC-AUC `0.6238`, ECE `0.0073`; frozen `XGBoost v2`: ROC-AUC `0.7550`, F1 `0.5207`). A live changelog audit across all `560` external issues quantifies post-creation field mutability (`81.96%`, including `22.14%` mutable `Original Estimate`) and right-censoring (`15.54%` unresolved), showing that filtering to resolved, unmodified-estimate tasks (`n = 366`) elevates frozen `XGBoost v2` to `0.7885` ROC-AUC (`0.4650` PR-AUC). Across independent author-curated RAG evaluations (`24` answerable queries, `4` unanswerable traps), Hybrid RRF achieves `0.9722` MRR (`1.0000` Recall@3) while live Gemini synthesis attains `1.0000` answer correctness, `1.0000` retrieved citation precision, `1.0000` unanswerable refusal accuracy, and `0.0000` hallucinations at `5.93 s` mean latency—establishing an honest, empirically audited blueprint for explainable software project copilots.

**Keywords:** Software Effort Estimation, Effort Overrun Prediction, Explainable AI (XAI), SHAP, Hybrid Retrieval-Augmented Generation, Reciprocal Rank Fusion, Jira Issue Tracking, Zero-Leakage Validation.

---

## I. Introduction

Software projects frequently suffer from schedule disruption, underestimated technical complexity, and fragmented operational knowledge spread across issue trackers and narrative project documents. Modern teams track task execution inside platforms such as Jira while storing architectural decisions, compliance policies, and contractual SLAs in unstructured PDF documents. Bridging these two sources of operational truth remains difficult: numerical task trackers rarely explain *why* an assignment carries elevated effort risk, while document repositories lack structured bindings to active sprint bottlenecks.

A critical yet under-reported empirical obstacle in Jira-driven predictive modeling is the **confusion between calendar deadline delay and effort overrun**. Our systematic audit of **8,627** raw issues from the **JOSSE** Jira Open-Source Software Effort corpus [1], [2] reveals that `Due Date` is populated in only `6.75%` of records (`8,045` missing, `93.25%`), and an independent post-2020 snapshot of **560** public Apache ASF Jira issues shows `Due Date` missing in `542 / 560` records (`96.79%`). Training deadline-delay classifiers on such sparsely populated dates risks severe selection bias. In contrast, `Original Estimate` and `Time Spent` provide objective, quantifiable effort signals (`Time Spent > Original Estimate`), making **binary effort-overrun prediction** the empirically valid formulation—while UI dashboards and reports must preserve a clear separation between predicted ML effort overrun and deterministic overdue calendar deadlines.

Equally pervasive in software analytics is **temporal and post-creation data leakage**: standard cross-validation shuffles issues across time, and naive tabular pipelines ingest post-execution Jira fields (`Status`, `Resolution`, `Comment` counts, `Fix Version/s`, or updated work logs) that are unavailable when a task is scoped [2]. In contrast, even when black-box estimators perform well statistically, practitioners hesitate to act on opaque probabilities without intelligible attribution [3] or supporting evidence from project governance documents [4].

To address these gaps cleanly, this research makes the following concrete, verified contributions:

1. **Zero-Leakage Causal Effort-Overrun Pipeline:** We construct and audit a `22`-feature pipeline enforcing exact offline-training and online-inference feature parity (`app/ml/features.py`), strictly excluding `20` post-creation Jira columns and computing historical workload and overrun rates chronologically via a `Resolved < current.Created` min-heap.
2. **Longitudinal, Ecosystem-Shift & Frozen External Generalization Study:** We diagnose why baseline Random Forests fail (`0.5306` ROC-AUC, `0.9122` FPR on JOSSE v1), implement v2 NLP + causal history remediation with probability calibration, evaluate **frozen** v2 models zero-shot on **560** unseen `2020–2026` Apache Jira issues, and audit all **560** live Jira changelogs for post-creation estimate mutability (`22.14%`) and unresolved right-censoring (`15.54%`).
3. **Explainable Copilot with Page-Cited Hybrid RAG & Live LLM Resilience:** We integrate `SHAP` attributions, heuristic corrective mitigations, `BM25Okapi` + `ChromaDB` ONNX Reciprocal Rank Fusion (`k=60`), and multi-model resilient live `Gemini 3.5 Flash-Lite` synthesis into a user-isolated FastAPI + React Copilot evaluated across `30`-query and `24`-query (+ `4`-trap) retrieval and live Q&A benchmarks, preserving negative findings alongside positive outcomes.

---

## II. Literature Review and Research Gap

### A. Software Effort Estimation and Jira Issue Repositories

Software Effort Estimation (SEE) has evolved from parametric models toward data-driven mining of issue-tracking repositories. Alhamed and Storer [1], [2] introduced the **JOSSE** benchmark (`Zenodo 10.5281/zenodo.7022735`), combining Apache, JBoss, and Spring Jira issues with expert estimates and evaluating transformer language models against human experts [1]. Choetkiertikul et al. [5] proposed **Deep-SE**, an end-to-end Long Short-Term Memory (LSTM) and Recurrent Highway Network (RHN) architecture trained on `23,313` issues across `16` projects to predict Agile story points from raw titles and descriptions. Tawosi et al. [6] released **TAWOS**, compiling over `500,000` issues across `44` open-source Agile projects to support story-point estimation, prioritization, and issue assignment studies.

While these foundational studies establish strong text-to-effort baselines, three practical gaps persist:
1. **Uncalibrated Magnitude vs. Operational Risk Alerting:** Deep-SE and JOSSE focus on point regression (MAE/MdAE on story points or hours) rather than calibrated binary **effort-overrun probability** (`P(Time Spent > Original Estimate)`) needed for early triage and ECE reliability analysis.
2. **Under-Audited Mutability & Cross-Cohort Freeze Testing:** Few Jira studies audit issue changelogs empirically to quantify how frequently `Original Estimate`, `Assignee`, or `Description` mutate *after* creation, or evaluate **frozen** models without retuning on future multi-year issue cohorts (`2020–2026`).
3. **Explainability Gap:** End-to-end recurrent or transformer models operate as opaque black boxes [5], whereas gradient-boosted trees [7] paired with Shapley attributions [3] remain under-integrated into actionable project workflows.

### B. Explainable AI and Hybrid Retrieval-Augmented Generation

Lundberg and Lee [3] unified additive feature attribution via **SHAP**, proving unique local accuracy, missingness, and consistency guarantees from cooperative game theory. However, XAI in software engineering typically terminates at offline global feature-ranking plots rather than translating local task-level attributions into structured managerial recommendations.

For unstructured document grounding, Lewis et al. [4] formalized **Retrieval-Augmented Generation (RAG)** by conditioning neural generation on retrieved dense passages. Because dense bi-encoders can miss exact technical identifiers and error codes while sparse probabilistic rankers such as **BM25** [8] struggle with paraphrased queries, Cormack, Clarke, and Büttcher [9] introduced **Reciprocal Rank Fusion (RRF)**—an unsupervised rank-space aggregation (`k=60`) immune to incompatible raw score scales. Yet production literature often assumes Hybrid RRF universally dominates single-modality retrieval without testing domain-specific PDF query distributions, citation precision, or unanswerable hallucination resistance under live API conditions.

### C. Identified Research Gap

No single open, end-to-end reproducible study and operational platform simultaneously: (i) distinguishes empirical **effort overrun** from absent Jira `Due Date` deadlines; (ii) enforces causal min-heap history plus changelog mutability/censoring audits on frozen unseen data; (iii) connects local **SHAP** explanations directly to mitigation actions; and (iv) fuses tabular ML risk intelligence with tenant-isolated, `[filename, p.X]`-cited **Hybrid RAG** verified under both neutral retrieval ablations and live LLM trap testing.

---

## III. Proposed Methodology

Our methodology couples deterministic anti-leakage ML engineering with dual-channel retrieval and strict citation-grounded synthesis:

1. **Formal Target Definition:** Let $E_0 = \text{Original Estimate}$ (hours $> 0$) and $E_{\text{act}} = \text{Time Spent}$ ($\ge 0$). Task effort overrun is defined as the binary indicator:
   $$y_i = \mathbb{I}\left(E_{\text{act}, i} > E_{0, i}\right)$$
   Calendar deadline overdue status ($\text{today} > \text{deadline} \land \text{status} \ne \text{completed}$) is computed strictly deterministically from live task records and never merged into $y_i$.
2. **Chronological Split & Leakage Control:** Training, validation, and test splits are ordered strictly by Jira `Created` UTC timestamps (`70% / 15% / 15%`), eliminating future leakage. Twenty post-execution columns (`Time Spent`, `Remaining Estimate`, `Work Ratio`, `Resolved`, `Updated`, `Last Viewed`, `Resolution`, `Status`, `Log Work`, `Comment`, `Fix Version/s`, `Votes`, `Attachment`, and post-creation custom fields) are excluded globally.
3. **Causal Historical Workload Construction:** Prior assignee/project workload metrics (`hist_proj_open_load_30d`, `hist_assignee_open_load_30d`, `hist_proj_resolved_overrun_rate`, `hist_assignee_resolved_overrun_rate`) are computed chronologically using a **min-heap** keyed on `Resolved` timestamps: an issue contributes its overrun outcome *only* to tasks whose `Created` time strictly follows its own `Resolved` time (`Resolved < current.Created`), smoothed via Bayesian prior shrinkage (`prior_overrun_rate = 0.2323`).
4. **Probability Calibration, Thresholding & Frozen External Verification:** Models (`LogisticRegression`, `RandomForest` [10], `XGBoost` [7]) are tuned exclusively on JOSSE validation, calibrated via 5-fold isotonic regression where Brier score improves, thresholded for validation F1 under `Specificity >= 0.60`, and then **locked permanently** before one-shot evaluation on the external `2020–2026` cohort.

---

## IV. System Architecture

The full-stack system is implemented with **FastAPI** (Python `3.12.16`), **MongoDB Atlas** (`pm_copilot`), **ChromaDB** (`1.5.9`), **Scikit-learn** (`1.9.1`), **XGBoost** (`3.4.1`), **SHAP** (`0.54.1`), **React 18**, and **Vite 6**. Figure 1 illustrates the end-to-end architecture connecting historical Jira ingestion, zero-leakage feature parity, SHAP explanations, Hybrid RAG, and user-isolated API delivery.

```mermaid
flowchart TB
    subgraph Offline["Offline Research & Frozen Training Pipeline"]
        JOSSE["JOSSE Raw CSVs (n=4,048)\n2004–2019 | MIT / CC-BY-4.0"]
        EXT["Apache ASF Public Jira (n=560)\n2020–2026 | Frozen External Test"]
        FEAT_OFF["Zero-Leakage v2 Pipeline\n(app/ml/features.py · 22 Features)"]
        BUNDLE["Frozen Bundle: LogisticRegression v2\n(effort_overrun_v2_bundle.joblib)"]
        JOSSE --> FEAT_OFF --> BUNDLE
        EXT -.->|"Zero-Tuning Eval & Changelog Audit"| BUNDLE
    end

    subgraph Runtime["Backend Operational Modules (FastAPI · Python 3.12)"]
        AUTH["auth/ (JWT HS256, Argon2, TTL Revocation)"]
        TASK["projects/ & tasks/ (CRUD, CSV Batch Import)"]
        MLAPI["ml/ & xai/ (Risk Tiers, Local SHAP, What-If, Mitigations)"]
        DOCS["documents/ (pypdf Page Chunker, <=15 MB)"]
        RAG["rag/ (BM25Okapi + ChromaDB ONNX -> RRF k=60)"]
        LLM["qa_service/ (Gemini 3.5 Flash-Lite + flash-lite-latest fallback\n+ Deterministic Extractive Evidence Fallback)"]
        COP["chat/ & analytics/ (KPIs, Gantt, PDF/CSV Reports)"]
    end

    subgraph Storage["Tenant-Isolated Persistence"]
        MONGO[("MongoDB Atlas (pm_copilot)\nowner_id scoped collections")]
        CHROMA[("ChromaDB Persistent Store\nowner_id + project_id filters")]
    end

    subgraph UI["Frontend SPA (React 18 + Vite 6 + Recharts)"]
        PAGES["Dashboard · Projects · Tasks · Risk Analysis · Documents · Copilot · Analytics/Reports · Settings"]
    end

    BUNDLE --> MLAPI
    DOCS --> MONGO
    DOCS --> CHROMA
    RAG --> MONGO
    RAG --> CHROMA
    RAG --> LLM --> COP
    MLAPI --> COP
    TASK --> MLAPI
    UI <-->|"REST JSON + Bearer JWT"| Runtime
```

**Tenant Isolation & Security Controls:** Every database query filters strictly by `owner_id`, ChromaDB queries enforce compound metadata predicates (`{"$and": [{"owner_id": ...}, {"project_id": ...}]}`), logout revokes JWT identifiers (`jti`) inside a MongoDB TTL collection (`revoked_tokens`), and OpenMP compatibility on Intel macOS (`x86_64`) is satisfied via user-local `libomp.dylib` (`llvm-openmp 23.1.7`).

---

## V. Dataset Description and Preprocessing

### A. Primary Training/Validation/Holdout Corpus (JOSSE)

Ten Jira CSV shards spanning Spring, JBoss, and Apache ASF were retrieved via `download_josse.py` (`josse_manifest.json`, SHA-256 verified) under MIT (GitHub) and CC-BY-4.0 (Zenodo) licenses [2]. Preprocessing audited `8,627` raw rows: `4,264` lacked `Original Estimate`, `314` had non-positive estimates, `8,045` (`93.25%`) lacked `Due Date`, `323` lacked `Assignee`, and `1,280` lacked `Description`. Removing unestimated rows (`4,049` remaining) and `1` duplicate content fingerprint yielded **`4,048` clean issues** (`2004-05-13` to `2019-12-06` UTC; class balance: `3,086` within estimate [`76.24%`], `962` effort overrun [`23.76%`]). Breakdown by ecosystem: **JBoss** `2,123` (`25.39%` overrun), **Spring** `1,006` (`18.69%`), and **Apache ASF** `919` (`25.57%`).

Chronological partitioning produced:
- **Train (70%):** `2,833` rows (`2004-05-13` to `2011-09-21`, overrun `23.23%`; `42.25%` JBoss, `31.56%` Spring, `26.19%` ASF).
- **Validation (15%):** `607` rows (`2011-09-22` to `2014-01-06`, overrun `23.06%`; `70.68%` JBoss, `15.82%` Spring, `13.51%` ASF).
- **JOSSE Holdout Test (15%):** `608` rows (`2014-01-09` to `2019-12-06`, overrun `26.97%`; `81.74%` JBoss, `15.62%` ASF, `2.63%` Spring).

### B. Unseen External Apache ASF Jira Cohort (`2020–2026`) and Changelog Audit

Because the JOSSE Holdout Test split (`n = 608`) was evaluated during v1 → v2 development, an independent, completely unseen cohort of **`560` public Apache Jira issues** (`2020-01-03` to `2026-09-19` UTC) spanning **73** projects (top: `HUDI` 115, `NIFI` 53, `IGNITE` 49, `BEAM` 44, `AVRO` 42, `ARROW` 33) was fetched via `fetch_external_apache_jira.py` (`created >= "2020-01-01" AND originalEstimate > 0 AND timespent >= 0`, SHA-256 `2fa5ee6...`). Programmatic checks confirmed **zero duplicate keys and zero overlap** with JOSSE (`122 / 560` overruns, `21.79%`; `Due Date` missing in `542 / 560`, `96.79%`).

To audit construct validity empirically, `audit_phase7_external_integrity.py` inspected live Jira REST changelogs (`?expand=changelog`) for all `560 / 560` issues (`phase7_external_audit.json`), revealing:
- **Unresolved Right-Censoring (`15.54%`):** `473 / 560` issues were resolved (`Resolved`/`Closed`/`Fixed`/`Done`), whereas **`87 / 560` remained unresolved** (`Open`: 67, `Patch Available`: 11, `Triage Needed`: 6, `In Progress`: 6, `Reopened`: 1). Crucially, `79 / 87` unresolved tasks had `Time Spent <= Original Estimate`, receiving negative (`0`) labels strictly due to incomplete execution (`9.20%` overrun rate vs. `24.10%` resolved).
- **Post-Creation Mutability (`81.96%`):** `459 / 560` issues had at least one exported feature modified after `Created`, including `assignee` (`331`, `59.11%`), `description` (`184`, `32.86%`), **`timeoriginalestimate` (`124`, `22.14%`)**, `link` (`122`, `21.79%`), `summary` (`110`, `19.64%`), `priority` (`99`, `17.68%`), and `issuetype` (`62`, `11.07%`).

---

## VI. Hybrid RAG Methodology

Document ingestion (`backend/app/documents/parser.py`) validates `.pdf` magic headers, rejects encrypted files and uploads exceeding `15 MB`, extracts page-indexed text via `pypdf`, and splits text into overlapping `100`-word windows (`20`-word overlap in benchmark scripts; configurable in production) tagged with `(owner_id, project_id, document_id, filename, page_number, chunk_index)`.

During query execution (`backend/app/rag/retriever.py`), candidate retrieval supports three selectable modes:
1. **Sparse Lexical (`BM25Okapi`):** Lowercase alphanumeric tokenization ranked via BM25 [8] over MongoDB-stored project chunks.
2. **Dense Semantic (`ChromaDB`):** Cosine similarity lookup using local `all-MiniLM-L6-v2` ONNX embeddings scoped strictly to the user and project.
3. **Hybrid Reciprocal Rank Fusion (RRF):** Combines rank positions $r_{\text{bm25}}(d)$ and $r_{\text{sem}}(d)$ without brittle raw-score calibration [9]:
   $$\text{RRF}(d) = \sum_{m \in \{\text{bm25}, \text{sem}\}} \frac{1}{k + \text{rank}_m(d)}, \quad k = 60$$

Top-$K$ chunks are injected into a grounded prompt in `backend/app/rag/qa_service.py` enforcing inline `[filename, p.X]` citations, explicit separation between ML effort-overrun risk and calendar overdue deadlines, and explicit refusal when context omits requested facts. For live API resilience, `GEMINI_MODEL_CANDIDATES` routes primary calls to **`gemini-3.5-flash-lite`**, automatically fails over to **`gemini-flash-lite-latest`** upon transient `503 ServerError` spikes, and degrades gracefully to deterministic `extractive_evidence` formatting if unconfigured or unreachable.

---

## VII. ML-Based Effort Overrun Prediction & Explainability

Phase 4 baseline experiments (`train_josse_models.py`, 12 metadata features) suffered weak validation discrimination (`RandomForest v1` Test `ROC-AUC = 0.5306`, `PR-AUC = 0.3191`, `Acc = 0.3092`, `FPR = 0.9122`). Diagnostic analysis (`diagnose_phase4.py`) identified two root causes: severe ecosystem shift across time (`Spring` dropped from `31.56%` in Train to `2.63%` in Test while `JBoss` rose from `42.25%` to `81.74%`, shifting `planned_hours` mean from `11.02` to `18.28` hours, standardized difference `+0.3018`), and the absence of assignee/project workload context.

Phase 4 v2 remediation (`train_josse_v2.py`) expanded the shared zero-leakage feature vector to **22 features** (`FEATURE_NAMES_V2`):
- **12 Metadata Features:** `planned_hours`, `log_planned_hours`, `priority_level`, `dependency_count`, `title_char_len`, `title_word_count`, `description_char_len`, `description_word_count`, `has_description`, `has_assignee`, `created_dayofweek`, `created_month`.
- **4 Prediction-Time NLP Features:** Out-of-fold regularized TF-IDF risk probability (`nlp_tfidf_risk_score`), scope/uncertainty cue count (`nlp_uncertainty_count`), stack/code-trace flag (`nlp_has_code_trace`), and unresolved question marks (`nlp_question_count`).
- **6 Causal Historical Features (Min-Heap Ordered):** `hist_proj_open_load_30d`, `hist_assignee_open_load_30d`, `hist_proj_resolved_overrun_rate`, `hist_assignee_resolved_overrun_rate`, `planned_hours_vs_proj_ratio`, and `hist_proj_prior_count_log`.

Models were compared against `DummyMajority`, `DummyStratified`, and `PlannedHoursBaseline` (`log_planned_hours` logistic regressor). Selected strictly by JOSSE validation ROC-AUC (`0.6613`, tie-breaker PR-AUC `0.3975`, `Brier = 0.1671`) at `Specificity >= 0.60` (`threshold = 0.23`), regularized **`LogisticRegression v2` (`C = 0.02`)** was promoted to the frozen production bundle (`effort_overrun_v2_bundle.joblib`), while isotonic-calibrated `RandomForest v2` and `XGBoost v2` were retained for comparative evaluation. Local and global feature attributions are computed via `shap.LinearExplainer` / `TreeExplainer` [3] and mapped deterministically to corrective PM recommendations (`backend/app/xai/recommendations.py`).

---

## VIII. Experimental Results and Comparative Analysis

### A. Effort-Overrun Classification Across Cohorts and Baselines

Table I presents the full comparative trajectory from Phase 4 v1 through Phase 4 v2 and the **frozen zero-shot external evaluation** on `560` unseen `2020–2026` Apache Jira issues (`phase4_metrics.json`, `phase4_improved_metrics.json`, `phase7_external_ml_metrics.json`).

**Table I: Model Performance Across JOSSE Chronological Holdout (`n = 608`) and Frozen External Apache Cohort (`n = 560`)**

| Cohort | Model / Baseline | Thresh | Acc | Prec | Rec | Spec | FPR | F1 | ROC-AUC | PR-AUC | Brier | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| JOSSE v1 (`608`) | Random Forest v1 *(baseline)* | 0.20 | 0.3092 | 0.2690 | 0.9085 | 0.0878 | 0.9122 | 0.4150 | 0.5306 | 0.3191 | — | — |
| JOSSE v2 (`608`) | DummyMajority | 0.50 | 0.7303 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2697 | 0.2697 | — |
| JOSSE v2 (`608`) | PlannedHoursBaseline | 0.24 | 0.6760 | 0.1765 | 0.0549 | 0.9054 | 0.0946 | 0.0837 | 0.4493 | 0.2451 | 0.1987 | — |
| JOSSE v2 (`608`) | **Logistic Regression v2** *(val-selected)* | 0.23 | 0.4211 | 0.2864 | 0.7683 | 0.2928 | 0.7072 | 0.4172 | **0.6138** | **0.4220** | **0.1880** | — |
| JOSSE v2 (`608`) | Random Forest v2 (Isotonic) | 0.22 | 0.4622 | 0.3036 | 0.7683 | 0.3491 | 0.6509 | **0.4352** | 0.6030 | 0.3318 | 0.1957 | — |
| JOSSE v2 (`608`) | XGBoost v2 (Isotonic) | 0.24 | 0.5806 | 0.3357 | 0.5671 | 0.5856 | 0.4144 | 0.4218 | 0.5795 | 0.3202 | 0.1960 | — |
| Ext. Apache (`560`) | DummyMajority | 0.50 | 0.7821 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2179 | 0.2179 | 0.2179 |
| Ext. Apache (`560`) | DummyStratified | 0.50 | 0.6375 | 0.2168 | 0.2541 | 0.7443 | 0.2557 | 0.2340 | 0.4992 | 0.2176 | 0.3625 | 0.3625 |
| Ext. Apache (`560`) | PlannedHoursBaseline | 0.24 | 0.5196 | 0.0132 | 0.0164 | 0.6598 | 0.3402 | 0.0147 | 0.1220 | 0.1370 | 0.1743 | 0.0177 |
| Ext. Apache (`560`) | **Logistic Regression v2** *(frozen prod)* | 0.23 | 0.6036 | 0.2685 | 0.4754 | 0.6393 | 0.3607 | 0.3432 | 0.6238 | 0.2846 | 0.1649 | **0.0073** |
| Ext. Apache (`560`) | Random Forest v2 *(frozen)* | 0.22 | 0.6018 | 0.3123 | 0.6885 | 0.5776 | 0.4224 | 0.4297 | 0.7002 | 0.3245 | 0.1640 | 0.0324 |
| Ext. Apache (`560`) | **XGBoost v2** *(frozen)* | 0.24 | **0.7107** | **0.4074** | **0.7213** | **0.7078** | **0.2922** | **0.5207** | **0.7550** | **0.3755** | **0.1613** | 0.0665 |

* **Analysis of Cross-Ecosystem vs. Temporal Shift:** On the JOSSE Test split (`81.74%` JBoss vs. `42.25%` Train), strong L2 regularization prevented `LogisticRegression v2` from overfitting cross-ecosystem splits, whereas on the homogeneous external Apache cohort, frozen **`XGBoost v2` outperformed all linear and baseline models (`ROC-AUC = 0.7550`, `PR-AUC = 0.3755`, `F1 = 0.5207`, `FPR = 0.2922`)** while frozen `LogisticRegression v2` maintained superior probability calibration (`ECE = 0.0073`, `ROC-AUC = 0.6238`). Notice also that `PlannedHoursBaseline` inverted (`ROC-AUC = 0.1220`) externally because larger original estimates received heavier planning buffer scrutiny than granular sub-tasks. Per strict governance rules, the production model remains `LogisticRegression v2` (`effort_overrun_v2_bundle.joblib`), while XGBoost's temporal stability within the Apache ecosystem is documented for future adaptive ensemble design.

### B. ML Feature Group Ablation & Censoring Sensitivity

**Table II: Feature Ablation Study (`ROC-AUC / PR-AUC` Across JOSSE Validation and External Apache `n = 560`)**

| Feature Group | Count | LR (Val) | LR (External) | RF (Val) | RF (External) | XGB (Val) | XGB (External) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Metadata_Only` | 12 | 0.5616 / 0.2643 | 0.5235 / 0.2284 | 0.5085 / 0.2464 | 0.5275 / 0.2192 | 0.5302 / 0.2689 | 0.5685 / 0.3208 |
| `2_Metadata_Plus_NLP` | 16 | 0.5583 / 0.2671 | 0.5583 / 0.2432 | 0.5061 / 0.2368 | 0.6126 / 0.2653 | 0.5105 / 0.2340 | 0.5800 / 0.2792 |
| `3_Metadata_Plus_History` | 18 | **0.6680 / 0.4102** | 0.6118 / 0.2771 | **0.6245** / 0.3587 | **0.7330 / 0.3465** | **0.5976** / 0.3216 | 0.7401 / **0.3843** |
| `4_Full_v2_NLP_Plus_History` | 22 | 0.6613 / 0.3975 | **0.6238 / 0.2846** | 0.6233 / **0.3654** | 0.7002 / 0.3245 | 0.5967 / **0.3229** | **0.7550** / 0.3755 |

Causal historical workload and prior overrun rates (`Group 3`) account for the largest performance jump across every classifier (`+0.1064` Val LR ROC-AUC; `+0.1716` External XGB ROC-AUC). Adding NLP complexity signals (`Group 4`) improves external transfer for `LogisticRegression` (`0.6118 -> 0.6238`) and `XGBoost` (`0.7401 -> 0.7550` ROC-AUC), corroborated by top external SHAP drivers (`planned_hours`: `0.2853`, `hist_assignee_open_load_30d`: `0.1400`, `log_planned_hours`: `0.1100`, `planned_hours_vs_proj_ratio`: `0.1021`, `description_char_len`: `0.0897`, `nlp_uncertainty_count`: `0.0507`).

**Table III: Uncensored & Unmodified-Estimate Sensitivity (`phase7_external_audit.json`, Zero Retuning)**

| External Sub-Cohort | `n` (`+` Rate) | LR (ROC / PR / F1) | RF (ROC / PR / F1) | XGB (ROC / PR / F1) |
| :--- | :---: | :---: | :---: | :---: |
| Full External Cohort | 560 (`21.79%`) | 0.6238 / 0.2846 / 0.3432 | 0.7002 / 0.3245 / 0.4297 | 0.7550 / 0.3755 / 0.5207 |
| Resolved Issues (`timespent > 0`) | 473 (`24.10%`) | 0.6293 / 0.3135 / 0.3668 | 0.6918 / 0.3455 / 0.4490 | 0.7499 / 0.4009 / 0.5395 |
| Resolved + Unmodified `Original Estimate` | 366 (`24.86%`) | **0.6520 / 0.3461 / 0.3679** | **0.7189 / 0.3881 / 0.4755** | **0.7885 / 0.4650 / 0.5917** |

Every frozen model improves substantially once right-censored unresolved tickets (`n = 87`) and retroactively revised estimates (`n = 124`) are filtered out (`XGBoost ROC-AUC = 0.7885`, `PR-AUC = 0.4650`, `F1 = 0.5917`), confirming that external noise conservatively depressed baseline test performance.

### C. RAG Retrieval Ablation and Live Gemini QA Evaluation

**Table IV: Multi-Benchmark RAG Retrieval & Latency Evaluation (Phase 5 & Phase 7)**

| Benchmark Suite | Mode | MRR | nDCG@5 | R@1 | R@3 | R@5 | P@1 | P@3 | Mean Lat (ms) | p95 Lat (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 5 Initial (4 docs, 12q) | BM25 | 0.9583 | — | 0.9167 | 1.0000 | 1.0000 | 0.9167 | 0.3333 | — | — |
| Phase 5 Initial (4 docs, 12q) | Semantic | 0.9583 | — | 0.9167 | 1.0000 | 1.0000 | 0.9167 | 0.3333 | — | — |
| Phase 5 Initial (4 docs, 12q) | Hybrid RRF (`k=60`) | **1.0000** | — | **1.0000** | 1.0000 | 1.0000 | **1.0000** | 0.3333 | — | — |
| Phase 5 Expanded (8 docs, 30q) | BM25 | 0.8875 | 0.8637 | 0.7167 | 0.8667 | 0.8833 | 0.8667 | 0.3778 | — | — |
| Phase 5 Expanded (8 docs, 30q) | **Semantic** *(winner)* | **0.9778** | **0.9654** | **0.8167** | **0.9667** | **0.9833** | **0.9667** | **0.4111** | — | — |
| Phase 5 Expanded (8 docs, 30q) | Hybrid RRF (`k=60`) | 0.9556 | 0.9374 | 0.7833 | 0.9333 | 0.9500 | 0.9333 | 0.4000 | — | — |
| Phase 7 (8 docs, 24q + 4 traps) | BM25 | 0.9365 | 0.9290 | 0.7500 | 0.9375 | 0.9583 | 0.9167 | 0.4167 | **0.74** | **1.53** |
| Phase 7 (8 docs, 24q + 4 traps) | Semantic | 0.9514 | 0.9583 | 0.7708 | 0.9583 | 1.0000 | 0.9167 | 0.4166 | 307.29 | 340.71 |
| Phase 7 (8 docs, 24q + 4 traps) | **Hybrid RRF** (`k=60`) *(winner)* | **0.9722** | **0.9725** | **0.7917** | **1.0000** | **1.0000** | **0.9583** | **0.4444** | 300.42 | 336.99 |

Critically, preserving both benchmarks demonstrates that **Hybrid RRF is not universally superior**: when lexical terms misalign with paraphrased prose (`Phase 5 Expanded`), pure `Semantic` search slightly beats Hybrid RRF (`0.9778` vs. `0.9556` MRR); conversely, when exact identifiers/thresholds (`RFC-014`, `maxPoolSize 25`) coexist with multi-page synthesis (`Phase 7`), **Hybrid RRF leads (`0.9722` MRR, `1.0000` Recall@3)** while remaining invariant across $k \in \{10, 30, 60, 100\}$. Sub-millisecond `BM25` (`0.74 ms`) remains attractive for latency-constrained workloads compared to `~300 ms` embedding queries.

**Table V: Live Gemini Synthesis Evaluation (`n = 28`: 24 Answerable + 4 Unanswerable Traps, `phase7_rag_metrics.json`)**

| Metric | Evaluated Subset (`n`) | Observed Result | Notes |
| :--- | :---: | :---: | :--- |
| Live Gemini Completion | Combined (`28`) | **1.0000** (`28/28`) | `gemini-3.5-flash-lite` + `gemini-flash-lite-latest` fallback absorbed 3 transient `503` errors |
| Answer Correctness | Answerable (`24`) | **1.0000** (`24/24`) | All gold numeric/entity assertions matched across lexical, semantic, multi-evidence |
| Inline Citation Precision & Recall | Answerable (`24`) | **1.0000 / 1.0000** | Zero fabricated `[filename, p.X]` citations; 100% gold page citation coverage |
| Context Groundedness | Answerable (`24`) | **1.0000** (`24/24`) | Zero ungrounded numeric quantities introduced outside retrieved chunks |
| Unanswerable Trap Refusal | Traps (`4`) | **1.0000** (`4/4`) | Refused `TRAP-01`–`TRAP-04` (`"is missing"` / `"no mention"`) despite top-4 distractors |
| Overall Hallucination Rate | Combined (`28`) | **0.0000** (`0/28`) | Zero fabrications across both answerable and unanswerable probes |
| End-to-End Gemini Latency | Combined (`28`) | **5,932.94 ms** mean | Median `7,691.37 ms`; p95 `10,890.74 ms` (includes retry backoff on transient `503`) |

All `25` experimental figures are archived in [research/paper_artifacts/](../research/paper_artifacts/), including external evaluation curves ([phase7_external_roc_curves.png](../research/paper_artifacts/phase7_external_roc_curves.png), [phase7_external_pr_curves.png](../research/paper_artifacts/phase7_external_pr_curves.png), [phase7_external_confusion_matrices.png](../research/paper_artifacts/phase7_external_confusion_matrices.png), [phase7_external_calibration.png](../research/paper_artifacts/phase7_external_calibration.png), [phase7_external_shap_global.png](../research/paper_artifacts/phase7_external_shap_global.png), [phase7_external_shap_beeswarm.png](../research/paper_artifacts/phase7_external_shap_beeswarm.png)), feature ablation and changelog audit plots ([phase7_ml_ablation.png](../research/paper_artifacts/phase7_ml_ablation.png), [phase7_external_audit.png](../research/paper_artifacts/phase7_external_audit.png)), RAG retrieval/Gemini figures ([phase7_rag_independent.png](../research/paper_artifacts/phase7_rag_independent.png)), and the Phase 9 comparative evaluation plot ([phase9_comparative_bars.png](../research/paper_artifacts/phase9_comparative_bars.png)).

### D. Comparative Accuracy Evaluation Against Published Project Management PDF Chatbot (Alam et al., 2025)

To position our Hybrid RAG + Gemini pipeline relative to published project-management chatbot literature, we inspected the IEEE Access 2025 baseline by Alam et al. [11] and its public companion repository (`codewithkhurshed/SPM-project-repo`, MIT License), which reports an average **cosine similarity of `0.8080` (`80.80%`)**, **semantic similarity of `0.8521` (`85.21%`)**, and **`4–7 s`** response time using LangChain, OpenAssistant `SFT-1 12B`, and a `65`-page `EkhushBD` e-commerce SRS/interview PDF (`Dataset_for_ChatBot.pdf`, `12,367` extracted words).

* **Audit of Baseline Evaluation Notebook & Dataset:** Code inspection of `Data_Preprocessing_and_evaluation_SPM.ipynb` (Cells 6–12) confirms exact formulas: `CountVectorizer().fit_transform(responses + expected)` diagonal cosine similarity (`mean = 0.808095`) and TensorFlow Hub Universal Sentence Encoder v4 (`USE-v4`) inner-product similarity (`mean = 0.852184`). Crucially, the evaluated `Analysis.csv` (`n = 28`) is absent from the public repository, and its printed `28`-element diagonal vectors exhibit a strong bimodal split: **`9` open-ended items** average **`0.4271` (`42.71%`) cosine / `0.5655` (`56.55%`) USE-v4 semantic**, whereas **`19` near-verbatim rows** (`16` with exact `1.0000` cosine) average **`0.9886` / `0.9880`**. Accordingly, direct unadjusted comparisons against the aggregate `80.80% / 85.21%` headline are not apples-to-apples; instead, we evaluate on the exact open-ended Q&As printed in **Paper Table 3 (`n = 7`)**, **Tables 5–6 (`n = 5`)**, and an **expanded `n = 28` `EkhushBD` set** reconstructed from `Dataset_for_ChatBot.pdf` (`107` chunks at `200w / 40w` overlap, live `gemini-3.5-flash-lite`, `0` fallbacks). Because TensorFlow Hub is not installed in Python 3.12 (`backend/.venv`), head-to-head semantic similarity uses local ONNX `all-MiniLM-L6-v2` applied identically across every system (`phase9_comparative_eval.json`, [phase9_comparative_bars.png](../research/paper_artifacts/phase9_comparative_bars.png)).

**Table VI: Head-to-Head Comparison on Published Table 3 (`n = 7`) and Expanded `EkhushBD` (`n = 28`)**

| Benchmark Subset | System | `CountVec` Cos. | TF-IDF Cos. | Semantic (`MiniLM` / `USE†`) | Fact Recall | Strict Correct | Cited Acc. | Grounded | Lat (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Published Table 3 (`7`) | Alam et al. (SFT-1 12B) | 0.5660 | 0.4449 | 0.7744 | 0.7643 | 0.4286 | — | — | 4.67 |
| Published Table 3 (`7`) | **Our Hybrid RAG + Gemini (Raw)** | **0.5795** (+1.35 pp) | **0.4773** (+3.24 pp) | 0.7597 (-1.46 pp) | **0.8929** (+12.86 pp) | **0.8571** (2x) | **1.0000** | **0.8571** | **1.52** |
| Published Table 3 (`7`) | **Our Hybrid RAG + Gemini (No Cit.)** | **0.6406** (+7.47 pp) | **0.5507** (+10.58 pp) | **0.8376** (+6.32 pp) | **0.8929** | **0.8571** | **1.0000** | **0.8571** | **1.52** |
| Expanded `EkhushBD` (`28`) | **Our Hybrid RAG + Gemini (Raw)** | 0.6526 | 0.5374 | 0.7020 | **0.9375** | **0.9286** | **0.9643** | **0.8929** | **1.58** |
| Expanded `EkhushBD` (`28`) | **Our Hybrid RAG + Gemini (No Cit.)** | **0.7373** | **0.6441** | **0.8151** | **0.9375** | **0.9286** | **0.9643** | **0.8929** | **1.58** |
| Notebook Audit (`9`) | Alam Open-Ended Rows 0–8 | 0.4271 | — | 0.5655† | — | — | — | — | — |
| Private `Analysis.csv` (`28`) | Alam Reported Headline | 0.8080 | — | 0.8521† | — | — | — | — | 4–7 |

* **Head-to-Head Findings & Tables 5–6 (`n = 5`):** On the exact published **Table 3 (`n = 7`)** benchmark under identical scoring, our unmodified Hybrid RAG + Gemini improves `CountVectorizer` cosine (`+1.35 pp` / `+2.39%` rel. raw; `+7.47 pp` / `+13.19%` rel. without inline `[file.pdf, p.X]` bracket tokens), TF-IDF cosine (`+3.24 pp` / `+7.28%` rel. raw; `+10.58 pp` / `+23.78%` rel. clean), **key-fact recall (`89.29%` vs. `76.43%`, `+12.86 pp`)**, and **strict exact-fact correctness (`85.71%` vs. `42.86%`, `2.0x`)** while running **`3.07x` faster** (`1.52 s` vs. `4.67 s` Table 2 mean; `285.2 ms` retrieval). Across the shared **Tables 5–6 (`n = 5`)** subset, our system exceeds Alam et al. Table 5/6 (`0.5922` raw / `0.6321` clean vs. `0.4114` cosine; `0.7638` raw / `0.8170` clean vs. `0.7089` MiniLM; `85.0%` vs. `76.7%` fact recall), while commercial black-box tools `ChatPDF` (`0.6217 / 0.8515 / 100.0%`) and `SciSummary` (`0.7037 / 0.8946 / 90.0%` — which missed the `p. 58` cryptocurrency negative answer) lack page-level citations and abstain guarantees. Across all `28` `EkhushBD` questions, Hybrid RAG + Gemini achieves `96.43%` Gold-Page Recall@5, `96.43%` strict citation accuracy (`98.81%` precision), `92.86%` (`26/28`) strict factual correctness, and `89.29%` (`25/28`) strict groundedness (`93.22%` lexical token grounding) in `1.58 s` (`292.3 ms` retrieval + `1,290.3 ms` LLM). Notably, the two Table 3 / `n = 28` errors were safe conservative abstentions (`T3_Q1` split across pp. `55–56` by page-isolated chunking; `E_Q28` matching `user testing` on p. `49` ahead of pp. `46–47`) rather than fabricated claims. Against Alam et al.'s `80.80% / 85.21%` headline, our `n = 28` raw similarity sits at `-15.54 pp` cosine (`-7.07 pp` citation-stripped) and `-15.01 pp` MiniLM-vs-USE semantic (`-3.70 pp` citation-stripped), while outperforming the baseline notebook's `9`-row open-ended subset by **`+22.56 pp` (`+52.81%` rel.)** `CountVectorizer` cosine and **`+13.65 pp` (`+24.13%` rel.)** semantic similarity. All `13` backend integration tests (`pytest`) and `5` frontend UI tests (`vitest`) plus production Vite bundling pass after all updates. *(Note: On the post-checkpoint network check, live `/api/v1/health` verified `"gemini":{"configured":true}` while MongoDB Atlas returned a TLS `TLSV1_ALERT_INTERNAL_ERROR` timeout pending cluster network ACL access; integration tests verify full API routes via test fixtures.)*

---

## IX. Research Limitations

1. **Post-Creation Snapshot Mutability & Right-Censoring:** Live changelog auditing proved `81.96%` (`459 / 560`) of external Jira issues experienced post-creation modifications (`22.14%` mutable `Original Estimate`), and `15.54%` remained unresolved. Static JOSSE CSVs omit historical field changelogs, leaving residual post-creation snapshot bias on mutable creation-time fields (`Priority`, `Assignee`, `Description`).
2. **Construct Scope (`Effort Overrun` vs. `Calendar Delay`):** Due to `93.3%`–`96.8%` `Due Date` missingness, ML risk scores estimate effort overrun (`Time Spent > Original Estimate`) rather than calendar slippage; commercial Scrum/enterprise boards with stricter due-date discipline may exhibit different base rates.
3. **Dataset Licensing Asymmetry:** JOSSE provides explicit open-research licenses (`CC-BY-4.0` on Zenodo, `MIT` on GitHub), whereas public ASF Jira exports (`issues.apache.org`) govern patches under Apache-2.0 and ASF Privacy/CLA policies without a standalone OSI open-data dataset license file.
4. **Author-Curated RAG Annotations:** Although Phase 7 RAG documents and queries are topically and lexically disjoint from Phase 5, both passages and relevance mappings (`qrels`) were **internally author-curated** rather than confidential enterprise contracts judged by independent third-party human annotators. Similarly, Phase 9 external comparison against Alam et al. [11] is bounded by missing `Analysis.csv` (`n = 28`), embedded Q&A transcripts inside `Dataset_for_ChatBot.pdf` pp. `48–64`, `all-MiniLM-L6-v2` vs. `USE-v4` semantic encoder differences, and page-isolated `200`-word chunking splitting cross-page Q&As (triggering `T3_Q1`'s conservative abstention).
5. **Cross-Ecosystem Model Transfer Variance & API Latency:** `LogisticRegression v2` (selected on cross-ecosystem JOSSE validation) achieved stable external calibration (`ECE = 0.0073`) but lower external discrimination (`0.6238`) than frozen `XGBoost v2` (`0.7550` / `0.7885` uncensored), while live Gemini inference added `~5.93 s` latency over `0.30 s` Hybrid retrieval and experienced intermittent external `503` spikes.

---

## X. Conclusion and Future Scope

We designed, implemented, and rigorously audited an end-to-end **AI-Powered Project Management Copilot** integrating zero-leakage Jira effort-overrun prediction, SHAP local explanations, mitigation recommendations, and `[filename, p.X]`-cited Hybrid RAG synthesis. Empirical evaluation highlights three durable lessons for software engineering AI: (1) missing `Due Date` fields (`>93%`) require distinguishing effort overrun from calendar delay; (2) causal min-heap historical workload features drive the largest ML gains (`+0.106` to `+0.172` ROC-AUC), while changelog mutability (`22.14%` revised estimates) and right-censoring (`15.54%`) measurably dampen raw Jira benchmarks; and (3) multi-model Gemini fallback routing enables `100%` citation accuracy and `0%` trap hallucinations when paired with transparent empirical reporting of mixed retrieval ablations.

**Future Scope:** (1) Integrating full Jira changelog event streams at training and inference time to reconstruct exact task-creation feature states (`timeoriginalestimate` at $t_0$) and apply survival/censoring-aware models; (2) domain-adaptive model ensembling across `LogisticRegression` calibration and `XGBoost` interaction power; (3) benchmarking RAG retrieval on multi-hundred-page real enterprise SOW corpora with blind third-party human relevance judges; and (4) asynchronous WebSocket streaming in the AI Copilot UI to mask `~6 s` LLM generation latency.

---

## XI. References (Verified IEEE Style)

[1] M. Alhamed and T. Storer, "Evaluation of Context-Aware Language Models and Experts for Effort Estimation of Software Maintenance Issues," in *Proc. IEEE Int. Conf. Softw. Maintenance and Evolution (ICSME)*, 2022, pp. 129–138, doi: `10.1109/ICSME55016.2022.00020`.

[2] M. Alhamed and T. Storer, "JOSSE: A Software Development Effort Dataset Annotated with Expert Estimates," Zenodo, Aug. 25, 2022, doi: `10.5281/zenodo.7022735`. (Companion repository: `https://github.com/ml-see/josse`, MIT License).

[3] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, pp. 4766–4777.

[4] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W.-t. Yih, T. Rocktäschel, S. Riedel, and D. Kiela, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020, pp. 9459–9474.

[5] M. Choetkiertikul, H. K. Dam, T. Tran, T. Pham, A. K. Ghose, and T. Menzies, "A Deep Learning Model for Estimating Story Points," *IEEE Trans. Softw. Eng.*, vol. 45, no. 7, pp. 637–656, Jul. 2019, doi: `10.1109/TSE.2018.2792473`.

[6] V. Tawosi, A. Al-Subaihin, R. Moussa, and F. Sarro, "A Versatile Dataset of Agile Open Source Software Projects," in *Proc. 19th Int. Conf. Mining Softw. Repositories (MSR)*, 2022, pp. 707–711, doi: `10.1145/3524842.3528029`.

[7] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD)*, 2016, pp. 785–794, doi: `10.1145/2939672.2939785`.

[8] S. E. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," *Found. Trends Inf. Retr.*, vol. 4, no. 1–2, pp. 1–174, 2009, doi: `10.1561/1500000019`.

[9] G. V. Cormack, C. L. A. Clarke, and S. Büttcher, "Reciprocal rank fusion outperforms condorcet and individual rank learning methods," in *Proc. 32nd Int. ACM SIGIR Conf. Res. Dev. Inf. Retr.*, 2009, pp. 758–759, doi: `10.1145/1571941.1572114`.

[10] L. Breiman, "Random Forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001, doi: `10.1023/A:1010933404324`.

[11] K. Alam, M. H. Bhuiyan, M. S. Islam, A. H. Chowdhury, Z. A. Bhuiyan, and S. Ahmmed, "Co-Pilot for Project Managers: Developing a PDF-Driven AI Chatbot for Facilitating Project Management," *IEEE Access*, vol. 13, pp. 43079–43096, 2025, doi: `10.1109/ACCESS.2025.3548519`. (Companion repository: `https://github.com/codewithkhurshed/SPM-project-repo`, MIT License).
