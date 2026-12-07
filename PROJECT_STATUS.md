# Project Status Checkpoint — AI-Powered Project Management Copilot

**Last Updated:** `2026-12-07T23:12:00+05:30`  
**Current Phase:** **Phase 7 Complete (All Checks 1–7 Verified Live) · Awaiting Approval for Phase 8 (Research Paper Preparation)**  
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
- **Verified Literature, Licenses & Figures:** Consolidated in [docs/phase7_research_report.md](docs/phase7_research_report.md) with live-verified DOIs (`10.5281/zenodo.7022735` CC-BY-4.0 / MIT, `10.1109/ICSME55016.2022.00086`, `10.1109/TSE.2018.2792473`, `10.1145/3524842.3528029`, `10.1145/2939672.2939785`, `10.1561/1500000019`, `10.1145/1571941.1572114`) and 24 PNG figures in `research/paper_artifacts/`.

---

## 3. Documented Limitations & Known Environment Notes

- **Jira Dataset Limitations:** `Due Date` missing in `93.3%` raw JOSSE and `96.8%` external Apache rows; `15.54%` unresolved censoring; `81.96%` post-creation mutability (`22.14%` mutable `Original Estimate`).
- **Licensing Notes:** JOSSE carries `CC-BY-4.0` (Zenodo) / `MIT` (GitHub); ASF public Jira (`issues.apache.org`) houses Apache-2.0 project artifacts without a standalone OSI dataset license file.
- **RAG Benchmark Caveat:** Phase 7 RAG passages and qrels (`8` docs, `24` pages, `24` queries + `4` traps) are topically disjoint from Phase 5 but internally **author-curated**, not independent third-party human annotations.
- **Observed Non-Blocking Warnings / Network Note:** `fpdf2` `ln=True` deprecation, Starlette `HTTP_422_UNPROCESSABLE_ENTITY` deprecation, Vite `705.83 kB` chunk warning, transient Atlas `ServerSelectionTimeoutError` on `/api/v1/health` depending on network ACL, and intermittent Gemini `503` load spikes mitigated by `GEMINI_MODEL_CANDIDATES`.

---

## 4. Next Step
- Awaiting explicit user approval to begin **Phase 8: Research Paper Preparation** using [docs/phase7_research_report.md](docs/phase7_research_report.md) and archived evaluation artifacts.
