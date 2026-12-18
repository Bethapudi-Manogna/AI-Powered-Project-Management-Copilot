# AI-Powered Project Management Copilot

A modular, research-grade full-stack web application combining project task management, **XGBoost / Scikit-learn** task delay prediction, **SHAP** explainable AI, **Hybrid RAG (BM25 + ChromaDB semantic search with RRF)**, and **Gemini API** conversational intelligence.

> **Current Milestone:** Phase 8 — Research Paper Complete ([docs/research_paper.md](docs/research_paper.md), [docs/research_paper_ieee.tex](docs/research_paper_ieee.tex), & [docs/research_paper_ieee.pdf](docs/research_paper_ieee.pdf)), grounded exclusively in audited Phase 4–7 empirical results.

---

## Implemented Features (Through Phase 3)

- **JWT Authentication (`POST /api/v1/auth/register`, `login`, `logout`, `GET /me`):**
  - Argon2 password hashing (`pwdlib[argon2]`), signed HS256 JWTs, and server-side token revocation in MongoDB (`revoked_tokens` TTL collection) on logout.
- **User-Scoped Authorization:**
  - All projects, tasks, CSV imports, and dashboard aggregations are strictly isolated per authenticated `owner_id`.
- **Projects Management (`/api/v1/projects`):**
  - Create, list, inspect, update, and delete projects (with cascade task deletion) and live task/progress rollups.
- **Tasks & CSV Batch Import (`/api/v1/tasks`):**
  - Full CRUD for tasks with deadlines, priorities (`low`, `medium`, `high`, `critical`), statuses (`todo`, `in_progress`, `blocked`, `completed`), assignees, planned hours, dependencies, and progress tracking (0–100%).
  - Validated CSV upload (`POST /api/v1/tasks/upload-csv`) with downloadable template (`GET /api/v1/tasks/csv-template`) and row-by-row validation error reporting.
- **Dashboard & Analytics (`/api/v1/dashboard/summary`):**
  - Real-time KPIs, Recharts progress/status/priority visualizations, and overdue / upcoming deadline indicators computed directly from MongoDB Atlas (`pm_copilot`).
- **ML Effort Overrun Prediction & Risk Assessment (`/api/v1/ml`):**
  - Trained and compared **Logistic Regression**, **Random Forest**, and **XGBoost** on **4,048 deduplicated JOSSE Jira issues** using strict prediction-time features and chronological 70/15/15 splits (`research/experiments/train_josse_models.py`).
  - Explicitly distinguishes **Effort Overrun Risk** (`Time Spent > Original Estimate`) from calendar deadline overdue status; classifies task and project risk into `Low`, `Medium`, `High`, and `Critical`.
- **SHAP Explainable AI & Corrective Recommendations:**
  - Computes global and per-task local SHAP attributions (`GET /api/v1/ml/projects/{id}/risk`, `GET /api/v1/ml/tasks/{id}/explain`, `POST /api/v1/ml/predict-what-if`) and generates actionable mitigation recommendations displayed on the **Risk Analysis** page.
  - Publication artifacts (confusion matrices, ROC/PR curves, SHAP plots, metrics JSON) saved in `research/paper_artifacts/` and `research/evaluation/`.
- **PDF Document Analysis & Hybrid RAG (`/api/v1/documents`, `/api/v1/rag`):**
  - PDF upload validation (`.pdf` magic header, max 15 MB, encrypted PDF detection), page-aware extraction (`pypdf`), and overlapping chunking anchored to `(document_id, page_number, chunk_index)`.
  - **BM25 (`rank-bm25`)** + **ChromaDB Semantic Retrieval (`all-MiniLM-L6-v2` ONNX)** fused via **Reciprocal Rank Fusion (`k=60`)**, strictly scoped per `owner_id` and `project_id`.
  - Grounded Q&A via **Gemini API (`google-genai`)** (with deterministic extractive-evidence fallback when `GEMINI_API_KEY` is unconfigured) returning inline `[filename, p.X]` citations and evidence-based project insights.
- **Advanced Analytics, Gantt Timeline & Exportable Reports (`/api/v1/analytics/overview`, `/api/v1/reports/export/pdf`, `/csv`):**
  - Assignee workload charts, ML risk distribution, overdue-by-priority breakdown, interactive Gantt timeline visualization, and downloadable executive PDF (`fpdf2`) and CSV reports.
- **Integrated AI Copilot (`/api/v1/chat/ask`, `/verify-gemini`):**
  - Combines live dashboard KPIs, ML effort-overrun risk (`LogisticRegression v2`), local SHAP highlights, corrective recommendations, and document evidence with `[filename, p.X]` citations.
- **Documentation, Research Paper & Scientific Audit:**
  - See [docs/research_paper.md](docs/research_paper.md), [docs/research_paper_ieee.tex](docs/research_paper_ieee.tex), [docs/phase7_research_report.md](docs/phase7_research_report.md), [docs/architecture.md](docs/architecture.md), [docs/api_spec.md](docs/api_spec.md), [docs/dataset_documentation.md](docs/dataset_documentation.md), and [docs/research_methodology.md](docs/research_methodology.md).

---

## Technology Stack

- **Frontend:** React.js 18 (Vite 6, React Router, Recharts, Lucide Icons)
- **Backend:** Python 3.12 + FastAPI + PyJWT + Pwdlib (Argon2)
- **Database:** MongoDB Atlas (`pm_copilot` via `pymongo` `AsyncMongoClient`)
- **Vector Store (Phase 5):** ChromaDB
- **LLM & Embeddings (Phase 5–6):** Google Gemini API (`google-genai`)
- **ML & XAI (Phase 4):** Scikit-learn, XGBoost, SHAP

---

## Repository Structure

```text
Project-Management-Copilot/
├── backend/         # FastAPI API, modular domain packages, tests, ML artifacts
├── frontend/        # React + Vite SPA
├── research/        # Datasets, reproducible experiment scripts, evaluation outputs
├── docs/            # Architecture and research methodology documentation
├── .env.example     # Environment variable template (copy to .env)
└── .gitignore
```

---

## Configuration

Copy `.env.example` to `.env` at the project root and populate your credentials:

```bash
cp .env.example .env
```

Environment variables:
- `MONGODB_URI`: Your MongoDB Atlas connection string (special characters in passwords must be URL-encoded)
- `MONGODB_DB_NAME`: `pm_copilot`
- `JWT_SECRET_KEY`: Strong random secret for signing JWTs
- `GEMINI_API_KEY`: Required starting in Phase 5–6

---

## Running Locally

### 1. Backend (FastAPI)

```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Run backend tests:

```bash
cd backend
.venv/bin/pytest -v
```

### 2. Frontend (React + Vite)

```bash
cd frontend
npm run dev
```

Run frontend tests & production build:

```bash
cd frontend
npm test
npm run build
```

Open `http://127.0.0.1:5173/` in your browser to register an account and use the dashboard.

---

## CSV Upload Format

Download a template directly from `GET /api/v1/tasks/csv-template` or inside the **Tasks → Upload CSV** modal.

Required columns:
- `title` (2–160 characters)
- `deadline` (`YYYY-MM-DD`)

Optional columns:
- `task_code`, `description`, `status` (`todo`, `in_progress`, `blocked`, `completed`), `priority` (`low`, `medium`, `high`, `critical`), `assignee`, `start_date` (`YYYY-MM-DD`), `planned_hours`, `progress` (`0`–`100`), `dependencies` (semicolon/comma-separated task codes)

---

## Research Integrity & Reproducibility

See [docs/research_methodology.md](docs/research_methodology.md) and [docs/dataset_documentation.md](docs/dataset_documentation.md) for strict rules on prediction-time feature availability (zero target leakage), JOSSE dataset provenance, and reproducible experiment logging.

### Reproducing Phase 4, Phase 5 & Phase 7 Research Experiments

```bash
cd /Users/manogna/Desktop/Project-Management-Copilot
backend/.venv/bin/python research/experiments/download_josse.py
backend/.venv/bin/python research/experiments/train_josse_models.py          # Phase 4 v1 baseline
backend/.venv/bin/python research/experiments/diagnose_phase4.py             # Train/Val shift diagnostic
backend/.venv/bin/python research/experiments/train_josse_v2.py              # Phase 4 v2 improved (NLP + causal history + calibration)
backend/.venv/bin/python research/experiments/fetch_external_apache_jira.py    # Phase 7 unseen 2020-2026 Apache Jira cohort (n=560)
backend/.venv/bin/python research/experiments/evaluate_phase7_external.py    # Phase 7 frozen external evaluation + ablation
backend/.venv/bin/python research/experiments/evaluate_rag.py                # Phase 5 12-query ablation
backend/.venv/bin/python research/experiments/evaluate_rag_expanded.py       # Phase 5 30-query expanded ablation
backend/.venv/bin/python research/experiments/evaluate_phase7_rag.py         # Phase 7 24-query + 4-trap RAG + latency + Gemini check
```
