# Project Status Checkpoint — AI-Powered Project Management Copilot

**Last Updated:** `2026-12-18T14:44:00+05:30`  
**Current Phase:** **Stage 2 Frontend UI Refinement Complete & Verified (`10` vitest passing, `vite build` clean on `Feature`) · Backend, ML Models & Research Artifacts Unmodified**  
**Workspace Root:** `/Users/manogna/Desktop/Project-Management-Copilot`

---

## 1. Executive Summary & Current Resume State

All Phase 7 and Pre-Phase-8 requirements (items 1–7) are **complete and verified**:

- **Live Gemini API Configured & Verified:** Backend restarted on `http://127.0.0.1:8000` with `.env` `GEMINI_API_KEY` loaded (`"gemini":{"configured":true}`), `/api/v1/chat/verify-gemini` succeeded (`verified: True`, `model: 'gemini-3.5-flash-lite'`), and `qa_service.py` includes automatic fallback to `gemini-flash-lite-latest` to survive transient `503 UNAVAILABLE` spikes.
- **Production ML Bundle Frozen & Preserved:** `backend/ml_artifacts/effort_overrun_v2_bundle.joblib` remains **`LogisticRegression v2`** (`22` features, threshold `0.23`, training prior `0.2323`), unmodified despite higher external `XGBoost v2` scores.

---

## 2. Completed Results Summary (Phases 4–7)

- **ML & External Apache Jira Audit (`phase7_external_ml_metrics.json`, `phase7_external_audit.json`):**
  - Unseen post-2020 Apache Jira (`n = 560`, `73` projects, `2020-01-03` to `2026-09-19`, zero overlap): Frozen `LogisticRegression v2` `ROC-AUC = 0.6238`, `PR-AUC = 0.2846`, `F1 = 0.3432`, `ECE = 0.0073`; `RandomForest v2` `ROC-AUC = 0.7002`, `PR-AUC = 0.3245`; `XGBoost v2` `ROC-AUC = 0.7550`, `PR-AUC = 0.3755`, `F1 = 0.5207`.
  - Changelog & Censoring Audit (`560 / 560` live changelogs): `15.54%` (`87`) unresolved (`79` right-censored); `81.96%` (`459`) modified post-creation (`22.14%` mutable `Original Estimate`). Strictly uncensored + unmodified-estimate subset (`n = 366`) lifted every model (`LR ROC 0.6520`, `RF ROC 0.7189`, `XGB ROC 0.7885`).
- **RAG Retrieval & Live Gemini Q&A (`phase7_rag_metrics.json`):**
  - Retrieval (`24q`): Hybrid RRF `MRR = 0.9722`, `nDCG@5 = 0.9725`, `R@3 = 1.0000`, `P@1 = 0.9583`, mean latency `300.42 ms` (`BM25`: `0.74 ms`, `Semantic`: `307.29 ms`). Phase 5 Expanded (`30q`: Semantic `0.9778` > Hybrid `0.9556`) preserved verbatim.
  - **Live Gemini Q&A (`n = 28`: `24` answerable + `4` traps):** `28/28` live Gemini completions (`100%`), Answer Correctness `1.0000`, Citation Format & Retrieved Precision `1.0000`, Gold Evidence Citation Recall `1.0000`, Groundedness `1.0000`, Unanswerable Trap Refusal `1.0000` (`4/4`), Overall Hallucination Rate `0.0000`, Mean Latency `5,932.94 ms` (`median = 7,691.37 ms`, `p95 = 10,890.74 ms`).
- **Verified Literature, Licenses & Figures:** Consolidated in [docs/phase7_research_report.md](docs/phase7_research_report.md) with live-verified DOIs (`10.5281/zenodo.7022735` CC-BY-4.0 / MIT, `10.1109/ICSME55016.2022.00020`, `10.1109/TSE.2018.2792473`, `10.1145/3524842.3528029`, `10.1145/2939672.2939785`, `10.1561/1500000019`, `10.1145/1571941.1572114`) and 24 PNG figures in `research/paper_artifacts/`.

---

## 3. Documented Limitations & Known Environment Notes

- **Jira Dataset Limitations:** `Due Date` missing in `93.3%` raw JOSSE and `96.8%` external Apache rows; `15.54%` unresolved censoring; `81.96%` post-creation mutability (`22.14%` mutable `Original Estimate`).
- **Licensing Notes:** JOSSE carries `CC-BY-4.0` (Zenodo) / `MIT` (GitHub); ASF public Jira (`issues.apache.org`) houses Apache-2.0 project artifacts without a standalone OSI dataset license file.
- **RAG Benchmark Caveat:** Phase 7 RAG passages and qrels (`8` docs, `24` pages, `24` queries + `4` traps) are topically disjoint from Phase 5 but internally **author-curated**, not independent third-party human annotations.
- **Observed Non-Blocking Warnings / Network Note:** Vite `713.36 kB` bundle size warning, intermittent Gemini `503` load spikes mitigated by `GEMINI_MODEL_CANDIDATES`, and MongoDB Atlas TLS rejection (`[SSL: TLSV1_ALERT_INTERNAL_ERROR]` to `copilotcluster.e9clfe6.mongodb.net` due to Atlas Network Access IP whitelist / paused M0 cluster). Previous `fpdf2` `ln=True` and Starlette `HTTP_422_UNPROCESSABLE_ENTITY` deprecation warnings were eliminated in Stage 1.

---

## 4. Phase 8–9 Deliverables & Current Status
- Completed publication-quality research manuscript in [docs/research_paper.md](docs/research_paper.md), complete two-column LaTeX source in [docs/research_paper_ieee.tex](docs/research_paper_ieee.tex), and compiled IEEE PDF in [docs/research_paper_ieee.pdf](docs/research_paper_ieee.pdf) (with embedded figures, Tables I–VI, Fig. 5 comparative bar chart, and verified references `[1]`–`[11]`).
- **Phase 9 Comparative Accuracy Evaluation (`research/experiments/evaluate_phase9_comparative.py`, `phase9_comparative_eval.json`, `phase9_comparative_eval.csv`, `phase9_comparative_summary.csv`, `research/paper_artifacts/phase9_comparative_bars.png`):**
  - Inspected Alam et al. (*IEEE Access*, vol. 13, 2025, `10.1109/ACCESS.2025.3548519`) and public repo `codewithkhurshed/SPM-project-repo` (`Dataset_for_ChatBot.pdf`: `65` pages, `107` chunks at `200w/40w`, MIT License; `Data_Preprocessing_and_evaluation_SPM.ipynb`).
  - Audited baseline notebook Cells 6–12: `CountVectorizer` cosine (`0.808095`) and `USE-v4` inner-product semantic (`0.852184`) across 28 absent `Analysis.csv` rows split into `9` open-ended items (`0.4271` cosine / `0.5655` semantic) and `19` near-verbatim items (`0.9886` / `0.9880`, `16` exact `1.0`).
  - **Table 3 Head-to-Head (`n = 7`):** Hybrid RAG + Gemini vs. Alam et al. (`SFT-1 12B`): `0.5795` (`0.6406` citation-stripped) vs. `0.5660` `CountVectorizer` cosine (`+1.35 pp` / `+7.47 pp`); `0.7597` (`0.8376` clean) vs. `0.7744` ONNX `all-MiniLM-L6-v2` semantic (`-1.46 pp` / `+6.32 pp`); **`89.29%` vs. `76.43%` fact recall (`+12.86 pp`)**; **`85.71%` vs. `42.86%` strict correctness (`2.0x`)**; `100%` cited accuracy; **`1.52 s` vs. `4.67 s` latency (`3.07x` faster)**.
  - **Expanded `EkhushBD` (`n = 28`, `0` Gemini fallbacks):** `0.6526` (`0.7373` clean) `CountVectorizer` cosine (`-15.54 pp` / `-7.07 pp` vs. `0.8080` mixed headline; `+22.56 pp` vs. `9`-row open notebook subset), `0.7020` (`0.8151` clean) MiniLM semantic (`-15.01 pp` / `-3.70 pp` vs. `0.8521` USE-v4), **`93.75%` fact recall, `92.86%` strict correctness, `96.43%` citation accuracy, `89.29%` groundedness, `96.43%` Gold-Page Recall@5, `1.58 s` mean latency**.
- Verified backend (`17 passed` pytest with zero deprecation warnings, including `PyMongoError -> HTTP 503 JSON` regression in `test_stage1_corrections.py`) and frontend (`8 passed` vitest + production `vite build`), leaving trained models (`effort_overrun_v2_bundle.joblib`), `.env` credentials, and Phases 4–9 research artifacts untouched.
- **Stage 1 Application Corrections (`APPLICATION_AUDIT.md`, `STAGE_1_IMPLEMENTATION_REPORT.md`):**
  - **Backend:** Unified `APP_VERSION` (`0.7.0` default matching `main.py`), added `ENVIRONMENT="production"` `JWT_SECRET_KEY` guard + global `PyMongoError` `HTTP 503` JSON exception handler (`main.py`), configured `tlsCAFile=certifi.where()` for `mongodb+srv://` (`database.py`), centralized `compute_task_rollup` and `summarize_project_risk`, added `ProjectUpdate`/`TaskUpdate` schema validators, eliminated Starlette `HTTP_422` and `fpdf2` `ln=True` deprecation warnings, dynamically populated `analytics/overview` & PDF `model_limitations` from Phase 4/7 metrics, added Copilot multi-turn prompt context + `DELETE /api/v1/chat/history` + `GEMINI_MODEL_CANDIDATES` fallback on `/chat/verify-gemini`, and exposed Phase 7/9 summaries on `/rag/benchmark`.
  - **Live Verification Note:** `/api/v1/health` (`200 OK`, Gemini live verified) and `POST /api/v1/auth/register` (`HTTP 503` JSON `ServerSelectionTimeoutError`) verified live; Atlas TLS handshake (`[SSL: TLSV1_ALERT_INTERNAL_ERROR]` to `ac-txxcddm-shard-00-*.e9clfe6.mongodb.net:27017` from public IP `106.192.25.181`) requires Atlas IP Access List update / unpausing cluster before live 8-page E2E testing.
  - **Frontend UI Cleanup (Current Milestone):** Transformed the research-heavy frontend across all 8 pages and sidebar into a clean, user-friendly project management interface while preserving every functional workflow, backend API, ML model, `.env` credential, IEEE research paper, and Phase 4–9 artifact untouched:
    - `Layout.jsx`: Simplified subtitle to `"AI Project Management"`, removed database technology & version footer, retained all 8 navigation items.
    - `DashboardPage.jsx` & `TasksPage.jsx`: Removed MongoDB-specific copy; renamed Tasks heading to `"Task Management"`, preserving CSV import, filters, dependencies, and delete confirmation.
    - `DocumentsPage.jsx`: Renamed to `"Project Documents"` and `"Ask Your Documents"`; removed `BM25`, `ChromaDB`, `RRF`, and `Hybrid RAG` jargon from primary UI; tucked search mode, `top_k`, and `Search Chunks` into collapsible `"Advanced Options"`; preserved PDF upload, chunk inspection, and `[filename, p.X]` citations.
    - `CopilotPage.jsx`: Renamed to `"AI Project Assistant"`; removed architecture banner; tucked retrieval algorithm selector under `"Advanced"` (retaining `"hybrid"` default); rewrote quick prompts cleanly while keeping `session_id`, `New Session`, `Clear`, citations, risk drivers, and recommendations.
    - `RiskAnalysisPage.jsx` & `ReportsPage.jsx`: Renamed Risk Analysis heading; removed JOSSE statistics, model algorithm names, and Phase 5/7/9 research benchmark sections from the standard user UI (`Research Benchmark` tab gated via `?research=1`), keeping a concise advisory effort-overrun disclaimer alongside probabilities, risk factors, What-If simulation, charts, Gantt timeline, and PDF/CSV/JSON exports.
    - `SettingsPage.jsx`: Kept authenticated account info visible and placed backend/MongoDB/Gemini connectivity diagnostics behind a collapsible `"System Status"` toggle.
    - **Verification:** `App.test.jsx` updated and verified (`9/9` vitest tests passing across Dashboard, Sidebar, Tasks, Documents, AI Copilot, Risk Analysis, Reports, Settings, and Auth; `vite build` succeeded cleanly in `3.33s`).
  - **Stage 2 Frontend UI Refinement (`Feature` branch):**
    - `MarkdownContent.jsx` & `textSanitizer.js`: Added `react-markdown` + `remark-gfm` rendering for headings, bold text, lists, and pipe tables, plus user-facing sanitization shielding standard responses from internal model names (`LogisticRegression v2`), training datasets (`JOSSE`), and pipeline jargon (`SHAP`, `BM25`, `ChromaDB`, `RRF`).
    - `ExpandableSources.jsx`: Reusable citation/sources component presenting compact expandable citation pills in Copilot (`Sources · Uploaded baseline documents`) and structured source cards in Documents showing filename, page number, short excerpt, and expandable full text.
    - `CopilotPage.jsx`: Rendered responses with `MarkdownContent`, removed redundant `"AI Response"` labels, added `Live Data` vs `Uploaded baseline documents` distinction, and used `ExpandableSources`.
    - `DocumentsPage.jsx`: Renamed `"Upload Document"`, `"Project Documents ({count})"`, and `"Sources ({count})"`; preserved PDF indexing, retrieval controls, citations, and `"Advanced Options"` (`Search Chunks`).
    - `RiskAnalysisPage.jsx` & `ReportsPage.jsx`: Simplified Risk Analysis labels and advisory notes; renamed Reports heading to `"Project Reports"`, simplified KPI/chart titles, moved prediction limitations behind `"About Estimates"`, moved JSON export into `"More Export Options"`, and harmonized open-task vs all-task population handling (`14` open tasks vs `15` total when `1` completed task exists, derived from `gantt_timeline` on the frontend with optional `"Open"` / `"All"` toggle).
    - `SettingsPage.jsx`, `preferences.js`, `App.jsx`, `Layout.jsx`: Redesigned Settings into `My Profile`, `Account & Security`, `Preferences` (persisted `localStorage` start page & compact tables), `Service Availability` (non-technical live `/health` status), and collapsed `Advanced System Information` (`FastAPI`, `MongoDB Atlas`, `Gemini`, versions). Preserved read-only profile fields (`PATCH /auth/me` & password-change endpoints remain absent in `backend/app/auth/router.py`).
    - **Verification:** `10/10` Vitest tests passing (covering Auth + all 8 pages, GFM Markdown, expandable citations, 14/15 population consistency, and Settings sections) and `vite build` succeeded cleanly in `3.87s`.
