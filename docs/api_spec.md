# API Specification (v0.6.0)

Base URL: `/api/v1` (Swagger UI available at `/docs`). All endpoints except `/health`, `/auth/register`, `/auth/login`, and `/tasks/csv-template` require `Authorization: Bearer <jwt>`.

## 1. System Health
- `GET /api/v1/health` — Service status, MongoDB Atlas connectivity, and `GEMINI_API_KEY` readiness.

## 2. Authentication (`/auth`)
- `POST /api/v1/auth/register` — Register user (`full_name`, `email`, `password`) and return JWT.
- `POST /api/v1/auth/login` — Verify Argon2 hash and return JWT.
- `POST /api/v1/auth/logout` — Revoke active JWT `jti` in MongoDB `revoked_tokens` TTL collection.
- `GET /api/v1/auth/me` — Return authenticated user profile.

## 3. Projects & Tasks (`/projects`, `/tasks`)
- `GET /api/v1/projects` / `POST /api/v1/projects` — List or create user-owned projects.
- `GET /PATCH/DELETE /api/v1/projects/{project_id}` — Fetch, update, or cascade-delete project (tasks, documents, chunks, vectors).
- `GET /api/v1/tasks` / `POST /api/v1/tasks` — Filter or create tasks with deadlines, priorities, assignees, dependencies, and progress.
- `GET /PATCH/DELETE /api/v1/tasks/{task_id}` — Fetch, update, or delete an owned task.
- `GET /api/v1/tasks/csv-template` — Download sample CSV import template.
- `POST /api/v1/tasks/upload-csv?project_id=...&skip_invalid=false` — Validate and batch-import CSV tasks with row-level error reporting.

## 4. ML Effort-Overrun Prediction & SHAP XAI (`/ml`)
- `GET /api/v1/ml/benchmark` — Return preserved v2 model metrics, simple baselines, Before-vs-After test comparison, and global SHAP importance.
- `GET /api/v1/ml/projects/{project_id}/risk` — Run task- and project-level effort-overrun predictions (`Low`, `Medium`, `High`, `Critical`), local SHAP attributions, and corrective recommendations.
- `GET /api/v1/ml/tasks/{task_id}/explain` — Local SHAP explanation and corrective actions for a single task.
- `POST /api/v1/ml/predict-what-if` — Simulate effort-overrun probability and SHAP explanations for hypothetical task attributes.

## 5. PDF Documents & Hybrid RAG (`/documents`, `/rag`)
- `GET /api/v1/documents` — List user-owned PDFs (optional `project_id` filter).
- `POST /api/v1/documents/upload?project_id=...` — Validate `.pdf` (magic bytes, <= 15 MB), extract pages, chunk, and index into MongoDB + ChromaDB.
- `GET /DELETE /api/v1/documents/{doc_id}` — Inspect extracted page-anchored chunks or delete document + vectors.
- `POST /api/v1/rag/search` — Retrieve chunks (`mode`: `hybrid`, `bm25`, `semantic`).
- `POST /api/v1/rag/ask` — Grounded Q&A with `[filename, p.X]` citations (`gemini` or `extractive_evidence`).
- `GET /api/v1/rag/projects/{project_id}/insights` — Combine tasks, ML risk, and PDF evidence into project insights.
- `GET /api/v1/rag/benchmark` — Return saved Phase 5 RAG retrieval evaluation metrics (`Recall@K`, `Precision@K`, `MRR`, `nDCG@5`).

## 6. Integrated AI Copilot (`/chat`)
- `POST /api/v1/chat/ask` — Integrated Copilot combining dashboard KPIs, ML effort-overrun predictions, local SHAP highlights, corrective recommendations, and Hybrid RAG citations.
- `GET /api/v1/chat/history` — Retrieve persisted user chat turns.
- `GET /api/v1/chat/gemini-status` / `POST /api/v1/chat/verify-gemini` — Inspect or test Gemini API connectivity.

## 7. Dashboard, Analytics, Gantt & Reports (`/dashboard`, `/analytics`, `/reports`)
- `GET /api/v1/dashboard/summary` — Live KPIs, status/priority breakdowns, overdue and upcoming tasks.
- `GET /api/v1/analytics/overview` — Workload by assignee, ML risk distribution, overdue-by-priority breakdown, Gantt timeline items, and model limitations.
- `GET /api/v1/reports/export/csv` — Downloadable CSV report of tasks, ML risk scores, top SHAP drivers, and recommendations.
- `GET /api/v1/reports/export/pdf` — Downloadable multi-section PDF executive report (`fpdf2`).
