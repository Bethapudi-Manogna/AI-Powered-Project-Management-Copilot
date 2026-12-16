# AI-Powered Project Management Copilot — Complete Read-Only Application Audit

**Audit Type:** Complete static & code-level read-only inspection (no application files modified; no secrets, passwords, keys, or `.env` values printed)  
**Workspace Root:** `/Users/manogna/Desktop/Project-Management-Copilot`  
**Stack Audited:** React 18 / Vite 6 (`frontend/src`), FastAPI (`backend/app`), MongoDB Atlas (`AsyncMongoClient`), ChromaDB (`chromadb`), `BM25Okapi`, `google-genai` (Gemini API), `scikit-learn` Logistic Regression + TF-IDF pipeline (`joblib`), and `shap.LinearExplainer`.  
**Classification Legend:**
- **Implemented:** End-to-end backend + frontend functionality present and verified in source and unit/integration suites.
- **Partially Implemented:** Implemented in part, with explicit scope bounds, client/server mismatches, missing sub-features, or unhandled edge cases.
- **UI Only:** Rendered in the UI without persistent or live backend integration.
- **Hardcoded:** Uses static constants, fallback literals, or fixed benchmark numbers instead of live/dynamic computation.
- **Missing:** Expected or implied capability absent from frontend, backend, or both.
- **Requires Testing:** Implemented in code (or exercised only via mocks/fakes such as `FakeDatabase`, `in_memory` ChromaDB, or `vi.spyOn(fetch)`), requiring live Atlas / browser / E2E verification.

---

## 1. Executive Summary & Architectural Overview

The application is structured as a Vite/React single-page frontend proxied (`/api` -> `http://127.0.0.1:8000` in [vite.config.js](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/vite.config.js#L6-L14)) to a FastAPI backend ([main.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/main.py#L32-L62)) serving 7 domain routers under `/api/v1` (plus root `/health`).

| Subsystem | Overall Classification | Key Evidence & Caveats |
| :--- | :--- | :--- |
| Authentication & Tenant Isolation | **Implemented** / **Requires Testing** (live Atlas) | Argon2 (`pwdlib`) + HS256 JWT + `revoked_tokens` TTL blacklist ([security.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/core/security.py), [dependencies.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/auth/dependencies.py)); insecure default `JWT_SECRET_KEY` fallback in [config.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/core/config.py#L34). |
| Projects & Tasks CRUD + CSV Batch | **Implemented** / **Requires Testing** (UI + live Atlas) | Full REST CRUD + CSV batch ingestion; UI tests in [App.test.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/App.test.jsx) do not mount `ProjectsPage` or `TasksPage`. |
| PDF Upload, Chunking & Hybrid RAG | **Implemented** / **Partially Implemented** (UI) | Page-anchored `pypdf` extraction + MongoDB `document_chunks` BM25 + ChromaDB `all-MiniLM-L6-v2` + RRF (`k=60`). Frontend omits search-only endpoint (`/rag/search`) and hardcodes `"Gemini 2.5 Flash"` badge in [DocumentsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/DocumentsPage.jsx#L397). |
| ML Effort Overrun + SHAP XAI | **Implemented** / **Partially Implemented** (live history features) | Frozen `LogisticRegression` v2 bundle (`22` features) + `shap.LinearExplainer` + rule-based recommendations. Live inference sets historical resolved overrun rates to constant `0.2323` (`prior_overrun_rate`) because app tasks have no `time_spent` field ([features.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/ml/features.py#L301-L302)). |
| Analytics, Gantt & PDF/CSV Reports | **Implemented** / **Hardcoded** (limitations block) | Live KPIs, Recharts charts, custom CSS Gantt, CSV stream, `fpdf2` PDF export; `model_limitations` dictionary in [analytics/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/router.py#L389-L400) and [report_pdf.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/report_pdf.py#L92-L97) hardcode Phase 4 test figures and stale `"Phase 7 evaluation is planned"` text. |
| AI Copilot Chat | **Partially Implemented** | Combines live dashboard, ML/SHAP, recommendations, and RAG with Gemini / extractive fallback; frontend omits `session_id` tracking and backend prompt excludes prior multi-turn chat history ([chat/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/chat/router.py#L119-L297)). |
| Settings & Health Checks | **Partially Implemented** | Read-only profile + health check + Gemini verification (`/chat/verify-gemini`); unhandled promise rejection if `healthApi.check()` throws ([SettingsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/SettingsPage.jsx#L15-L23)); no editable account or app settings. |
| Test Coverage | **Partially Implemented** / **Requires Testing** | Backend: `13` `pytest` tests pass using `FakeDatabase` (`conftest.py`) and in-memory ChromaDB (`VectorStoreManager(in_memory=True)`). Frontend: `5` `vitest` tests pass using mocked `fetch`. No live Atlas integration test or browser E2E suite. |

---

## 2. Authentication, Authorization & Database Architecture (Items 4 & 11)

### 2.1 Authentication & Authorization Implementation
- **Registration (`POST /api/v1/auth/register`, [auth/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/auth/router.py#L33-L78)):** Validates `full_name` (`2–100` chars, trimmed `>=2`), `EmailStr`, and `password` (`8–128` chars) via `UserRegisterRequest` ([auth/schemas.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/auth/schemas.py#L8-L21)). Lowercases/strips email, hashes password with `pwdlib.PasswordHash.recommended()` (Argon2, [security.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/core/security.py#L13-L23)), inserts into `users` with fixed `"role": "researcher"`, and issues an HS256 JWT (`create_access_token`). **Status: Implemented** (**Requires Testing** against real Atlas).
- **Login (`POST /api/v1/auth/login`, [auth/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/auth/router.py#L81-L105)):** Verifies password against `password_hash`, returns `AuthTokenResponse` (`access_token`, `token_type: "bearer"`, `expires_in_minutes: 60`, `user`). **Status: Implemented**.
- **Logout & Token Revocation (`POST /api/v1/auth/logout`, [auth/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/auth/router.py#L108-L121)):** Inserts token `jti` and `expires_at` into `revoked_tokens` (TTL index `expireAfterSeconds=0` in [database.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/core/database.py#L52-L56)). Client `AuthContext.logout()` ([AuthContext.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/context/AuthContext.jsx#L58-L70)) calls API then always clears `localStorage` key `pm_copilot_token` ([client.js](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/api/client.js#L2-L14)). **Status: Implemented**.
- **Request Guard (`get_current_auth` / `get_current_user`, [dependencies.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/auth/dependencies.py#L16-L76)):** Validates Bearer token (`sub`, `jti`, `exp` required), checks `revoked_tokens`, validates `ObjectId(sub)`, fetches user from `users`. **Status: Implemented**.
- **Row-Level Owner Isolation:** Enforced across `projects`, `tasks`, `documents`, `document_chunks`, `chat_messages`, and ChromaDB (`where={"$and": [{"owner_id": owner_id}, ...]}` in [vector_store.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/vector_store.py#L45-L89)) via `get_owned_project`, `get_owned_task` ([utils.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/core/utils.py#L30-L61)), and `_get_owned_document` ([documents/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/documents/router.py#L22-L35)), returning `403 Forbidden` on cross-user access and `404` when absent. **Status: Implemented**.
- **Security Findings / Gaps:**
  1. `Settings.JWT_SECRET_KEY` defaults to `"replace-with-a-64-char-random-secret"` in [config.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/core/config.py#L34) if omitted from env. (**Partially Implemented** — lacks startup guard rejecting default secret in non-dev environments).
  2. JWT stored in `localStorage` (`pm_copilot_token`) rather than `HttpOnly` cookie, and no token refresh or email verification flow exists. (**Missing**).
  3. Global benchmark endpoints (`GET /api/v1/ml/benchmark`, `GET /api/v1/rag/benchmark`, `POST /api/v1/ml/predict-what-if`, `GET /api/v1/chat/gemini-status`, `POST /api/v1/chat/verify-gemini`) require authentication (`get_current_user`) but accept no `owner_id` scoping; `GET /api/v1/tasks/csv-template` and `GET /api/v1/health` are intentionally unauthenticated.

### 2.2 MongoDB Collections & Vector Store Schemas
Defined via `DatabaseManager.ensure_indexes()` ([database.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/core/database.py#L45-L78)) and router insertions:

| Store / Collection | Indexes Created | Stored Document Fields (Code-Verified) |
| :--- | :--- | :--- |
| MongoDB `users` | `email` (`unique=True`) | `_id`, `full_name`, `email`, `password_hash`, `role` (`"researcher"`), `created_at` ([auth/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/auth/router.py#L53-L60)) |
| MongoDB `revoked_tokens` | `jti` (`unique=True`), `expires_at` (`expireAfterSeconds=0`) | `jti`, `expires_at` ([auth/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/auth/router.py#L116-L120)) |
| MongoDB `projects` | `(owner_id, updated_at DESC)` | `_id`, `owner_id`, `name`, `description`, `status`, `start_date` (ISO str/`None`), `target_end_date` (ISO str/`None`), `budget` (`float`/`None`), `created_at`, `updated_at` ([projects/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/projects/router.py#L98-L110)) |
| MongoDB `tasks` | `(owner_id, project_id)`, `(owner_id, deadline)` | `_id`, `owner_id`, `project_id`, `task_code`, `title`, `description`, `status`, `priority`, `assignee`, `start_date`, `deadline`, `planned_hours`, `progress`, `dependencies` (`list[str]`), `created_at`, `updated_at` ([tasks/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/tasks/router.py#L132-L148)) |
| MongoDB `documents` | `(owner_id, project_id)` | `_id`, `owner_id`, `project_id`, `project_name`, `filename`, `file_size_bytes`, `sha256`, `page_count`, `chunk_count`, `created_at` ([documents/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/documents/router.py#L103-L113)) |
| MongoDB `document_chunks` | `(owner_id, project_id, document_id)` | `chunk_id`, `document_id`, `owner_id`, `project_id`, `filename`, `page_number`, `chunk_index`, `char_count`, `word_count`, `text`, `tokens` (`list[str]`), `created_at` ([documents/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/documents/router.py#L125-L140)) |
| MongoDB `chat_messages` | `(owner_id, created_at DESC)` | `owner_id`, `session_id`, `project_id`, `message`, `answer`, `answer_mode`, `citations`, `shap_highlights`, `recommendations`, `created_at` ([chat/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/chat/router.py#L270-L282)) |
| ChromaDB `pm_copilot_chunks` | HNSW (`cosine`) persisted at `backend/chroma_db` | Vector ID (`chunk_id`), document (`text`), `all-MiniLM-L6-v2` ONNX default embedding, metadata `{document_id, owner_id, project_id, filename, page_number, chunk_index}` ([vector_store.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/vector_store.py#L10-L43), [documents/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/documents/router.py#L141-L159)) |

> **Runtime DB Connectivity Note:** All 13 backend unit/integration tests mock MongoDB via `FakeDatabase`/`FakeCollection` ([conftest.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/tests/conftest.py#L65-L171)). Live persistence against MongoDB Atlas depends on network/IP ACL connectivity (**Requires Testing** on target deployment environment).

---

## 3. Global Shell & Unauthenticated Entry Audit

| Component / Route | Evidence | Audit Details | Status |
| :--- | :--- | :--- | :--- |
| `AuthPage` (`/auth` fallback when `!user`) | [AuthPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/AuthPage.jsx) | Tabs (`Login`, `Create Account`), form fields (`fullName` minLen 2 when registering, `email` type `email` required, `password` minLen 8 register / 1 login required), `Sign In` / `Register & Sign In` submit -> `authApi.login` / `authApi.register`. | **Implemented** / **Requires Testing** (no Vitest submission test) |
| `Layout` (Sidebar & Topbar) | [Layout.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/components/Layout.jsx) | Renders all 8 `NavLink` items, mobile menu open (`Menu`) & close (`X` + backdrop) buttons, user pill (`full_name \|\| email`), `Logout` button (`authApi.logout()`). Footer hardcodes `"Database: MongoDB Atlas"` and `"pm_copilot · v0.6.0"`, and brand subtitle hardcodes `"AI Project Management · Phase 6"` ([Layout.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/components/Layout.jsx#L73-L96)). | **Implemented** / **Hardcoded** (brand/footer labels) |
| `PlaceholderPage.jsx` | [PlaceholderPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/PlaceholderPage.jsx) | Unused legacy scaffold component; not imported in [App.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/App.jsx). | **UI Only** (dead code) |

---

## 4. Page-by-Page Comprehensive Audit (All 8 Pages)

### 4.1 Dashboard Page (`/dashboard`)
- **Source Files:** [DashboardPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/DashboardPage.jsx), [analytics/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/router.py#L72-L199), [analytics/schemas.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/schemas.py#L9-L73).
- **Components & Buttons:**
  1. `Filter dashboard by project` `<select>` -> updates `selectedProject` and triggers `loadData(selectedProject)` (`projectsApi.list()` + `dashboardApi.summary(projectId)`). **Status: Implemented**.
  2. `Refresh` `<button>` -> calls `loadData(selectedProject)`. **Status: Implemented**.
  3. 4 KPI Cards (`Projects`, `Total Tasks`, `Average Progress`, `Overdue Tasks`) -> fed live from `summary.kpis`. **Status: Implemented**.
  4. Empty-state `Go to Projects` `<Link to="/projects">`. **Status: Implemented**.
  5. 3 Recharts charts (`Project Average Progress (%)` BarChart, `Task Status Distribution` PieChart, `Task Priority Breakdown` BarChart) -> dynamic data from `project_progress`, `status_breakdown`, `priority_breakdown`. **Status: Implemented**.
  6. `Overdue Task Indicators` card w/ `View All` `<Link to="/tasks?overdue=true">` & table (`overdue_task_list`, capped at 15 items backend-side). **Status: Implemented**.
  7. `Upcoming Deadlines (Next 14 Days)` card w/ `Manage Tasks` `<Link to="/tasks">` & table (`upcoming_deadlines`, capped at 10 items backend-side). **Status: Implemented**.
- **Endpoints & Collections:** `GET /api/v1/projects`, `GET /api/v1/dashboard/summary?project_id=...`; reads `projects` and `tasks` scoped by `owner_id`.
- **Disabled / Non-Functional / Missing / Gaps:**
  - `Refresh` button disables only while `loading === true`. No non-functional buttons.
  - `total_planned_hours` is computed and returned by `DashboardKPIs` ([analytics/schemas.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/schemas.py#L20)), **unused** on `DashboardPage` (**Partially Implemented**).
  - Hardcoded status/priority color maps in UI ([DashboardPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/DashboardPage.jsx#L28-L40)).
  - Frontend [App.test.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/App.test.jsx) never renders `/dashboard` explicitly (**Requires Testing** in UI suite; backend `/dashboard/summary` tested in `test_auth_projects_tasks.py`).

### 4.2 Projects Page (`/projects`)
- **Source Files:** [ProjectsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/ProjectsPage.jsx), [projects/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/projects/router.py), [projects/schemas.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/projects/schemas.py).
- **Components & Buttons:**
  1. `New Project` `<button>` & empty-state `Create Project` `<button>` -> `openCreateModal()` opens Create modal. **Status: Implemented**.
  2. Table row actions: `Tasks` `<Link to="/tasks?project_id=...">`; `Edit` `<button aria-label="Edit ...">` -> `openEditModal(proj)`; `Delete` `<button aria-label="Delete ...">` -> `setDeleteTarget(proj)` opens confirmation modal. **Status: Implemented**.
  3. Create/Edit `<Modal>`: `Close` (`X`), `Cancel`, and `Create Project` / `Update Project` submit -> calls `projectsApi.create(payload)` or `projectsApi.update(id, payload)` then `loadProjects()`. **Status: Implemented**.
  4. Delete `<Modal>`: `Close`, `Cancel`, `Confirm Delete` -> calls `projectsApi.remove(id)` then `loadProjects()`. **Status: Implemented**.
- **Form Fields & Validations:**
  - **Required:** `name` (`minLength=2`, max `120`, non-whitespace validator `clean_name`).
  - **Optional:** `description` (default `""`, max `2000`), `status` (`"planning" | "active" | "on_hold" | "completed"`, default `"active"`), `budget` (`number >= 0`, UI `step="0.01"`, formatted as USD `$` in UI table), `start_date` (`YYYY-MM-DD` / `null`), `target_end_date` (`YYYY-MM-DD` / `null`).
  - Cross-field validation: `start_date <= target_end_date` enforced in `ProjectBase.validate_dates` and manually in `update_project` ([projects/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/projects/router.py#L151-L155)).
- **Endpoints & Collections:** `GET /api/v1/projects`, `POST /api/v1/projects`, `PATCH /api/v1/projects/{project_id}`, `DELETE /api/v1/projects/{project_id}` (`GET /api/v1/projects/{project_id}` exists in backend only, uncalled by frontend). Reads/writes `projects`, `tasks`, `documents`, `document_chunks`, and ChromaDB `pm_copilot_chunks` (cascade delete).
- **Gaps & Findings:**
  - Delete confirmation modal warning ([ProjectsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/ProjectsPage.jsx#L367-L371)) only mentions deleting `task_count` task(s) and **omits** notifying the user that uploaded PDFs, chunks, and vector embeddings are also cascade-deleted by `delete_project` ([projects/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/projects/router.py#L183-L185)).
  - `ProjectUpdate` schema ([projects/schemas.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/projects/schemas.py#L45-L64)) lacks `@model_validator` for `validate_dates`, relying on the router handler check.
  - Budget currency label `$` / `(USD, optional)` is **Hardcoded** in UI; backend stores a currency-agnostic float.
  - Frontend interactions are untested in `App.test.jsx` (**Requires Testing**).

### 4.3 Tasks Page (`/tasks`)
- **Source Files:** [TasksPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/TasksPage.jsx), [tasks/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/tasks/router.py), [tasks/schemas.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/tasks/schemas.py), [tasks/csv_parser.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/tasks/csv_parser.py).
- **Components & Buttons:**
  1. `Upload CSV` `<button>` (`disabled={projects.length === 0}`) -> opens CSV modal (`openCsvModal`). **Status: Implemented**.
  2. `New Task` `<button>` (`disabled={projects.length === 0}`) -> opens Create Task modal (`openCreateTask`). **Status: Implemented**.
  3. Filter controls card: `Project` `<select>`, `Status` `<select>`, `Priority` `<select>`, `Search` `<input>`, `Overdue tasks only` checkbox -> re-fetches `tasksApi.list(...)` via `useEffect`. **Status: Implemented**.
  4. Row buttons: `Edit` icon button -> `openEditTask(task)`; `Delete` icon button -> immediately calls `handleDeleteTask(task)` (`DELETE /api/v1/tasks/{id}`) with **no confirmation dialog**. **Status: Implemented**.
  5. Create/Edit Task `<Modal>`: `Cancel`, `Create Task` / `Update Task` -> `tasksApi.create` or `tasksApi.update`. **Status: Implemented**.
  6. CSV Upload `<Modal>`: `Sample CSV` `<a href="/api/v1/tasks/csv-template">` download link, `Cancel`, `Upload CSV` submit -> `tasksApi.uploadCsv(csvProjectId, csvFile, skipInvalid)`. **Status: Implemented**.
- **Form Fields & Validations:**
  - **Required (Task):** `project_id` (required on create, disabled on edit at [TasksPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/TasksPage.jsx#L490)), `title` (`2–160` chars, trimmed `>=2`), `deadline` (`YYYY-MM-DD`, HTML5 `required`).
  - **Optional (Task):** `task_code` (max `40`, uppercased, auto-generated `TSK-<6HEX>` if omitted), `description` (default `""`, max `2000`), `status` (`todo|in_progress|blocked|completed`), `priority` (`low|medium|high|critical`), `assignee` (default `"Unassigned"`, max `100`), `start_date` (`YYYY-MM-DD` / `null`), `planned_hours` (`0..10000`, default `8.0`, UI `step="0.5"`), `progress` (`0..100` slider, auto-set to `100` when `status === "completed"`), `dependencies` (comma/semicolon string in UI split to deduplicated `list[str]`).
  - Backend validations: `start_date <= deadline`, no self-dependency (`task_code` cannot appear case-insensitively in `dependencies`). Note: `dependencies` references arbitrary task codes (referential existence of dependency codes is NOT checked against DB).
- **Endpoints & Collections:** `GET /api/v1/projects`, `GET /api/v1/tasks`, `POST /api/v1/tasks`, `PATCH /api/v1/tasks/{id}`, `DELETE /api/v1/tasks/{id}`, `POST /api/v1/tasks/upload-csv`, `GET /api/v1/tasks/csv-template` (`GET /api/v1/tasks/{id}` exists in backend only, uncalled by frontend). Reads/writes `tasks` and `projects` (`updated_at`).
- **Gaps & Findings:**
  - `filterProject` and `overdueOnly` read `useSearchParams()` only inside `useState` initializers ([TasksPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/TasksPage.jsx#L43-L46)); URL query changes while already on `/tasks` do not update filters.
  - `list_tasks` search filter (`search` query param) executes server-side in Python across `title`, `assignee`, and `task_code` (does not search `description`) ([tasks/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/tasks/router.py#L107-L116)).
  - Frontend Tasks/CSV workflows have zero Vitest coverage (**Requires Testing**).

### 4.4 Documents Page (`/documents`)
- **Source Files:** [DocumentsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/DocumentsPage.jsx), [documents/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/documents/router.py), [documents/parser.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/documents/parser.py), [rag/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/router.py).
- **Components & Buttons:**
  1. `Filter documents by project` `<select>` -> sets `filterProject`, reloads `documentsApi.list(filterProject)`. **Status: Implemented**.
  2. PDF Upload form: `Target Project` `<select>`, `PDF File` `<input accept=".pdf,application/pdf">`, `Upload & Index PDF` button (`disabled={uploading || projects.length === 0}`) -> `documentsApi.upload(uploadProject, pdfFile)`. **Status: Implemented**.
  3. `Generate Evidence-Based Project Insights` `<button>` (`disabled={loadingInsights || projects.length === 0}`) -> `ragApi.projectInsights(targetPid)` where `targetPid = filterProject || uploadProject || projects[0]?.id`. **Status: Implemented** / **Partially Implemented** (ambiguous fallback target when filter is `"All Projects"`).
  4. Indexed Documents table: `Chunks` button -> `documentsApi.detail(doc.id)` opens `Modal`; `Delete` trash icon -> immediately calls `documentsApi.remove(doc.id)` (no confirmation modal). **Status: Implemented**.
  5. Hybrid RAG Q&A form: `question` `<input required>`, `Retrieval mode` `<select>` (`hybrid`, `bm25`, `semantic`), `Ask Documents` `<button>` -> `ragApi.ask({ question, project_id: filterProject || null, mode: retrievalMode, top_k: 5 })`. **Status: Implemented**.
  6. Extracted Chunks `<Modal>`: shows `page_count`, `chunk_count`, truncated `sha256` prefix, and all `chunks_preview` cards; close via `X` button. **Status: Implemented**.
- **Validations:** PDF extension `.pdf`, non-empty, `<= 15 MB` (`MAX_PDF_BYTES`), starts with `%PDF-` magic header, not encrypted (`reader.is_encrypted`), `>= 1` non-empty extracted text page (no OCR for image-only scanned PDFs); RAG question `min_length=2`, `max_length=2000`.
- **Hardcoded / Unused / Bugs:**
  - **Hardcoded Mismatch:** Line `397` of [DocumentsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/DocumentsPage.jsx#L397) displays literal `"Gemini 2.5 Flash"` when `qaResult.answer_mode === "gemini"`, whereas backend `DEFAULT_GEMINI_MODEL` in [qa_service.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/qa_service.py#L16-L17) is `"gemini-3.5-flash-lite"` (with fallback `"gemini-flash-lite-latest"`).
  - **Unused Client/Backend Capability:** `ragApi.search` (`POST /api/v1/rag/search`) is implemented in [rag/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/router.py#L54) and [client.js](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/api/client.js#L144) but has **no UI** (**Missing** UI surface; `top_k` is hardcoded to `5` in UI).

### 4.5 AI Copilot Page (`/copilot`)
- **Source Files:** [CopilotPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/CopilotPage.jsx), [chat/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/chat/router.py).
- **Components & Buttons:**
  1. Gemini Readiness Badge -> dynamic from `chatApi.geminiStatus()` (`Gemini (<model>) Ready` vs `Extractive Mode`). **Status: Implemented**.
  2. `Copilot project context` `<select>` (`All Projects (Portfolio)` or project ID) and `Copilot retrieval mode` `<select>` (`hybrid`, `semantic`, `bm25`) -> scopes history load and `/chat/ask` calls. **Status: Implemented**.
  3. 3 Quick Prompt buttons (`QUICK_PROMPTS` hardcoded array at [CopilotPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/CopilotPage.jsx#L6-L10)) -> immediately invokes `sendMessage(q)`. **Status: Implemented** / **Hardcoded** prompts.
  4. KPI Context Cards (`Dashboard Context`, `ML Risk & SHAP Context`) -> appear only after sending a query in the current mount (`latestSnapshot`), showing task counts and project risk tier. **Status: Implemented**.
  5. Chat transcript bubbles -> renders `history` (`chatApi.history(projectId)`, max 25 turns returned by backend default), including `answer_mode` badge, answer text, `SHAP Risk Drivers`, `Corrective Recommendations` (sliced to `.slice(0, 2)` in UI vs up to 4 returned by API), and `citations` pills. **Status: Implemented**.
  6. Chat input form -> `<input required>` + `Send` button (`disabled={sending}`) -> `chatApi.ask(...)`. **Status: Implemented**.
- **Endpoints & Collections:** `GET /api/v1/projects`, `GET /api/v1/chat/history`, `GET /api/v1/chat/gemini-status`, `POST /api/v1/chat/ask`; writes `chat_messages` and reads `projects`, `tasks`, `documents`, `document_chunks`, ChromaDB.
- **Gaps & Findings:**
  - `CopilotPage.jsx` never passes `session_id` to `chatApi.ask`, so backend generates a new `uuid4().hex[:12]` on every single message ([chat/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/chat/router.py#L129)).
  - Multi-turn conversation history is persisted in MongoDB `chat_messages` and displayed on screen, **but prior turns are NOT fed into the Gemini prompt** (`generate_grounded_answer` is stateless single-turn QA per request) (**Partially Implemented**).
  - No button to clear/delete chat history (**Missing**).

### 4.6 Risk Analysis Page (`/risk-analysis`)
- **Source Files:** [RiskAnalysisPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/RiskAnalysisPage.jsx), [ml/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/ml/router.py), [ml/service.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/ml/service.py), [ml/features.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/ml/features.py), [xai/recommendations.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/xai/recommendations.py).
- **Components & Buttons:**
  1. 3 Tab buttons (`Project Risk`, `What-If Simulator`, `Research Benchmark`) switching `activeTab`. **Status: Implemented**.
  2. Methodological Distinction Info Banner -> renders `benchmark.distinction_note` & `selected_model`. **Status: Implemented**.
  3. **`Project Risk` tab:** Project `<select>`, `Re-evaluate` button (`mlApi.projectRisk(selectedProjectId)`), 4 KPI cards (`Project Risk Tier`, `Open Tasks Analyzed`, `High / Critical Effort Risk`, `Calendar Overdue Tasks`), `Project-Level Corrective Recommendations`, clickable `Task Risk Rankings` rows (`onClick={() => setSelectedTask(t)}`), and right-side task panel with Recharts horizontal `ShapChart` (top 8 by `abs(shap_value)`) + local task `RecommendationsList`. **Status: Implemented**.
  4. **`What-If Simulator` tab:** Form initialized with hardcoded sample defaults (`"Refactor distributed task scheduler"`, `24`h, `"high"`, `2` deps, `has_assignee: true`), inputs `title` (`required`, `minLength=2`), `description`, `planned_hours` (`min=0`, `step=0.5`), `priority`, `dependency_count` (`min=0`), checkbox `Task has a dedicated assignee`, and `Predict & Explain` button -> `mlApi.predictWhatIf`. **Status: Implemented**.
  5. **`Research Benchmark` tab:** Displays `dataset_summary` (`4048` issues, `23.76%`), `before_vs_after_test` banner, baselines + validation/test model metrics table, and Global SHAP Recharts bar chart. **Status: Implemented**.
- **Gaps & Findings:**
  - `mlApi.explainTask(taskId)` (`GET /api/v1/ml/tasks/{task_id}/explain`) exists in backend and `client.js`, but `RiskAnalysisPage.jsx` never calls it because `/ml/projects/{project_id}/risk` already eagerly embeds full `shap_contributions` and `recommendations` for every task.
  - What-If UI does not expose optional `start_date` field accepted by `WhatIfPredictionRequest` ([ml/schemas.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/ml/schemas.py#L76)).
  - Risk benchmark view displays Phase 4 JOSSE v2 metrics only (`phase4_improved_metrics.json`) and does **not** surface Phase 7 external Apache Jira evaluation (`phase7_external_ml_metrics.json`) or changelog audit (`phase7_external_audit.json`).
  - Frontend tests in `App.test.jsx` mock `/ml/benchmark` only and do not test `projectRisk` click-to-inspect or `What-If` form submission (**Requires Testing**).

### 4.7 Reports Page (`/reports`)
- **Source Files:** [ReportsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/ReportsPage.jsx), [GanttChart.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/components/GanttChart.jsx), [analytics/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/router.py), [report_pdf.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/report_pdf.py).
- **Components & Buttons:**
  1. `Filter analytics by project` `<select>` (`All Projects Portfolio` or project ID) -> reloads `analyticsApi.overview(projectId)`. **Status: Implemented**.
  2. `Refresh` button -> calls `loadAnalytics(selectedProject)`. **Status: Implemented**.
  3. `Export CSV` button -> calls `analyticsApi.downloadCsv(selectedProject)` (`GET /api/v1/reports/export/csv`). **Status: Implemented**.
  4. `Export PDF` button -> calls `analyticsApi.downloadPdf(selectedProject)` (`GET /api/v1/reports/export/pdf`). **Status: Implemented**.
  5. `JSON` button -> serializes in-memory `overview` JSON state directly in browser (`Blob`) and downloads `pm-copilot-analytics-YYYY-MM-DD.json`. **Status: Implemented**.
  6. `Scientific Transparency & Limitations` banner -> renders `overview.model_limitations`. **Status: Hardcoded** backend values (see below).
  7. 4 KPI cards + 3 Recharts charts (`Assignee Workload`, `ML Effort-Overrun Risk Distribution` PieChart, `Overdue vs. On-Track Tasks by Priority` stacked BarChart). **Status: Implemented**.
  8. `Project Timeline & Gantt Visualization` ([GanttChart.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/components/GanttChart.jsx)) -> plots horizontal progress-filled bars (`Completed` green, `On Track` blue, `High/Critical Effort Risk` amber, `Overdue` red). **Status: Implemented** / **Partially Implemented** (omits dependency visualization despite `dependencies` being returned by `/analytics/overview`).
  9. Conditional `Phase 5 Expanded RAG Benchmark` table -> rendered from `GET /api/v1/rag/benchmark` (`ragBench.expanded`). **Status: Implemented** / **Partially Implemented** (hardcoded to Phase 5 Expanded; ignores Phase 5 Initial, Phase 7, and Phase 9 evaluation JSONs).
- **Hardcoded / Stale / Truncation Findings:**
  - `model_limitations` in [analytics/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/router.py#L389-L400) and [report_pdf.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/report_pdf.py#L93-L96) hardcode `LogisticRegression (v2)` Phase 4 holdout metrics (`ROC-AUC=0.6138`, `PR-AUC=0.4220`, `FPR=0.7072`) and stale text `"an independent Phase 7 evaluation is planned"` even though Phases 7–9 were already executed.
  - PDF report tables truncate to `12` assignees, `18` tasks, `8` recommendations, and `10` documents ([report_pdf.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/report_pdf.py#L120-L173)), whereas CSV export includes all tasks in scope.
  - Download helpers (`downloadCsv`, `downloadPdf`) hardcode fixed filenames `"pm_copilot_report.csv"` and `"pm_copilot_report.pdf"` regardless of project filter.

### 4.8 Settings Page (`/settings`)
- **Source Files:** [SettingsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/SettingsPage.jsx), [health.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/api/health.py), [chat/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/chat/router.py#L83-L115).
- **Components & Buttons:**
  1. `Authenticated Account` read-only card -> renders `user.full_name`, `user.email`, `user.role` from `AuthContext`. **Status: Implemented**.
  2. `Verify Gemini API` `<button>` -> calls `POST /api/v1/chat/verify-gemini` and displays alert banner (`verified` / `detail`). **Status: Implemented** / **Partially Implemented**.
  3. `Re-check` `<button>` -> calls `healthApi.check()` (`GET /api/v1/health`) and updates `FastAPI Backend`, `MongoDB Atlas`, and `Gemini API Key` KPI cards. **Status: Implemented**.
- **Bugs, Duplicates & Missing Features:**
  - **Unhandled Rejection Bug:** `checkHealth()` ([SettingsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/SettingsPage.jsx#L15-L23)) uses `try ... finally` with **no `catch` block**; a failed `/health` request fails silently in UI and logs an unhandled rejection.
  - **Verification Route Divergence:** `POST /api/v1/chat/verify-gemini` ([chat/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/chat/router.py#L99-L102)) calls only `DEFAULT_GEMINI_MODEL` (`gemini-3.5-flash-lite`) without falling back to `gemini-flash-lite-latest`, whereas `_generate_with_gemini` ([qa_service.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/qa_service.py#L56-L70)) iterates over `GEMINI_MODEL_CANDIDATES`.
  - **Unused Duplicate File:** [frontend/src/api/health.js](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/api/health.js) duplicates `healthApi.check()` in [client.js](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/api/client.js#L62-L64) and is never imported.
  - **Missing Capabilities:** No profile edit, password reset/change, API key configuration UI, model selector, or account deletion (**Missing**).

---

## 5. Deep-Dive Technical Audits (Items 7–15)

### 5.1 Duplicate, Dead, or Divergent Code Inventory
1. **Duplicate KPI/Overdue Logic:** `_compute_rollup` ([projects/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/projects/router.py#L17-L45)), `get_dashboard_summary` ([analytics/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/router.py#L72-L199)), `_build_overview_and_predictions` ([analytics/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/router.py#L202-L402)), and `chat_with_copilot` ([chat/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/chat/router.py#L145-L212)) independently recompute project completion/overdue/average progress/project risk score (`0.5 * mean_p + 0.5 * max_p`).
2. **Duplicate Health Client:** `frontend/src/api/health.js` vs `healthApi.check()` in `frontend/src/api/client.js`.
3. **Unused Exported/Router Endpoints:**
   - `GET /api/v1/projects/{project_id}` (`projects/router.py`)
   - `GET /api/v1/tasks/{task_id}` (`tasks/router.py`)
   - `GET /api/v1/ml/tasks/{task_id}/explain` (`ml/router.py`, `mlApi.explainTask` in `client.js`)
   - `POST /api/v1/rag/search` (`rag/router.py`, `ragApi.search` in `client.js`)
4. **Unused Component:** `frontend/src/pages/PlaceholderPage.jsx`.
5. **Version / Branding Drift:** `Settings.APP_VERSION` is `"0.2.0"` ([config.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/core/config.py#L23)), `FastAPI(..., version="0.6.0")` ([main.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/main.py#L37)), `frontend/package.json` `"version": "0.3.0"`, and `Layout.jsx` displays `"Phase 6"` & `"v0.6.0"`.

### 5.2 Actual ML Prediction Inputs, Outputs, Feature Parity & SHAP Pipeline (Item 12)
- **Active Artifact Loaded:** [effort_overrun_v2_bundle.joblib](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/ml_artifacts/effort_overrun_v2_bundle.joblib) (`89 KB`; legacy v1 `effort_overrun_bundle.joblib` also remains in `backend/ml_artifacts/` unused).
- **Verified Bundle Spec:** `model_name = "LogisticRegression"`, `decision_threshold = 0.23`, `prior_overrun_rate = 0.23226261913166255`, `risk_thresholds = {"medium": 0.3, "high": 0.55, "critical": 0.75}`, `pipeline` steps `["imputer", "scaler", "clf"]`, plus bundled TF-IDF text risk pipeline `nlp_text_pipeline` and `shap.LinearExplainer` initialized on scaled `shap_background_imputed` ([ml/service.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/ml/service.py#L47-L109)).
- **22 Exact Model Inputs (`FEATURE_NAMES_V2`, [features.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/ml/features.py#L29-L52)):**
  - *12 Metadata:* `planned_hours`, `log_planned_hours` (`log1p`), `priority_level` (`low:1, medium:2, high:3, critical:4`), `dependency_count`, `title_char_len`, `title_word_count`, `description_char_len`, `description_word_count`, `has_description`, `has_assignee` (`assignee != ""` and `!= "unassigned"`), `created_dayofweek`, `created_month` (derived from `start_date` if present, else `created_at`).
  - *4 NLP:* `nlp_uncertainty_count` (`UNCERTAINTY_PATTERN` regex match count over 24 complexity/ambiguity keywords), `nlp_has_code_trace` (`CODE_TRACE_PATTERN`), `nlp_question_count` (`?` count), `nlp_tfidf_risk_score` (`nlp_text_pipeline.predict_proba([title + description])[0, 1]`, fallback `0.2323`).
  - *6 Historical Workload / Velocity:* `hist_proj_open_load_30d`, `hist_assignee_open_load_30d` (computed in `extract_features_from_task_doc` from sibling MongoDB project tasks with `other_dt <= ref_dt`, `status != "completed"`, and within `30d`), `planned_hours_vs_proj_ratio` (`planned_hours / max(0.5, mean_prior_hours)` capped at `50.0`), `hist_proj_prior_count_log`, **and** `hist_proj_resolved_overrun_rate` & `hist_assignee_resolved_overrun_rate`.
  - **Critical Inference Parity Constraint (Partially Implemented):** Because live PM Copilot `tasks` do not record `time_spent` after completion, `extract_features_from_task_doc` sets `hist_proj_resolved_overrun_rate` and `hist_assignee_resolved_overrun_rate` to constant `prior_overrun_rate` (`0.2323`) for every task ([features.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/ml/features.py#L301-L302)). In `predict_what_if`, all 6 historical features default (`open_load=0`, `prior_count=0`, `mean_hours=4.0`, rates=`0.2323`).
- **Outputs:**
  - Task level (`TaskRiskPrediction`): `effort_overrun_probability`, `risk_level` (`Low` `<0.30`, `Medium` `0.30–0.55`, `High` `0.55–0.75`, `Critical` `>=0.75`), `prediction_target: "effort_overrun"`, `model_name: "LogisticRegression (v2)"`, `features_used`, sorted `shap_contributions` (top positive/negative log-odds drivers), and rule-based `recommendations` ([recommendations.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/xai/recommendations.py)).
  - Project level (`ProjectRiskAssessment`): aggregates open-task probabilities (`project_risk_score = 0.5 * mean_open + 0.5 * max_open`), classifies tier, and adds project-level recommendations.

### 5.3 Actual RAG Retrieval & Citation Implementation (Item 13)
1. **Document Parsing & Chunking ([parser.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/documents/parser.py#L11-L136)):** Page-by-page `pypdf.PdfReader` text extraction (`clean_extracted_text`), chunked independently per page with `chunk_words = 200`, `overlap_words = 40` (prevents cross-page bleeding while preserving exact `page_number` per chunk; can split content spanning page boundaries).
2. **Dual Indexing ([documents/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/documents/router.py#L123-L160)):** Stores chunks and pre-tokenized lowercase `[a-z0-9]+` tokens in MongoDB `document_chunks`, and upserts chunk text + metadata into persistent ChromaDB (`backend/chroma_db`, cosine distance -> `similarity = max(0, 1 - dist)` using ChromaDB's default local `all-MiniLM-L6-v2` ONNX embedder).
3. **Hybrid Retrieval (`retrieve_chunks` in [retriever.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/retriever.py#L14-L188)):**
   - Candidate limit: `max(top_k * 3, 15)`.
   - `bm25`: Loads all user's/project's `document_chunks` from MongoDB into memory and scores with `BM25Okapi` (includes small-corpus fallback `<= 3` chunks scoring token overlap `0.01 * overlap` if IDF goes non-positive).
   - `semantic`: Queries ChromaDB with strict `$and` filter (`owner_id` + optional `project_id`).
   - `hybrid`: Combines lists via Reciprocal Rank Fusion `1 / (60 + rank)` (`DEFAULT_RRF_K = 60`), tie-breaking by `semantic_score`, then `bm25_score`.
4. **Grounded QA & Citations ([qa_service.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/qa_service.py#L20-L136)):**
   - Formats top-`k` chunks as `[Evidence i] Source: filename, Page: X`, adds optional project/ML/SHAP/recommendation context, and instructs Gemini (`gemini-3.5-flash-lite` -> fallback `gemini-flash-lite-latest`) to include inline `[<filename>, p.<page_number>]` citations and state missing evidence explicitly.
   - If `GEMINI_API_KEY` is unconfigured or all candidate Gemini calls fail, deterministically falls back to `extractive_evidence` bulleted snippets with `[<filename>, p.<page_number>]` prefixes.
   - `citations` array in JSON responses is built deterministically from the retrieved `chunks` (`chunks_to_citations`, 220-char excerpt + `rrf_score`), independent of which subset Gemini cited inline in prose.

### 5.4 CSV Import Requirements & Accepted Column Names (Item 14)
Verified in [csv_parser.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/tasks/csv_parser.py#L13-L223) and [tasks/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/tasks/router.py#L155-L231):
- **File Constraints:** Must end in `.csv` (HTTP 400 otherwise), non-empty, `<= 5 MB` (`MAX_CSV_BYTES`), UTF-8 (`utf-8-sig` BOM tolerated).
- **Header Normalization:** Case-insensitive; strips surrounding whitespace and converts spaces/hyphens (`\s|-`) to underscores `_`.
- **Required Columns (`REQUIRED_COLUMNS`):**
  - `title` (2–160 non-whitespace chars)
  - `deadline` (`YYYY-MM-DD`, accepted aliases: `due_date`, `end_date`)
- **All Accepted Canonical Headers & Aliases (`HEADER_ALIASES`):**

| Canonical Column | Accepted Aliases | Format / Constraints & Defaults |
| :--- | :--- | :--- |
| `task_code` | `code`, `task_id` | Optional, max `40`, uppercased; duplicate non-empty codes inside CSV rejected; auto-generated `TSK-<6HEX>` if omitted |
| `title` *(Required)* | — | String `2–160` chars |
| `description` | — | Optional, max `2000`, default `""` |
| `status` | — | Optional (`todo`, `in_progress`, `blocked`, `completed`), spaces -> `_`, lowercased, default `"todo"` |
| `priority` | — | Optional (`low`, `medium`, `high`, `critical`), lowercased, default `"medium"` |
| `assignee` | `owner` | Optional, max `100`, default `"Unassigned"` |
| `start_date` | — | Optional `YYYY-MM-DD`; validated `<= deadline` |
| `deadline` *(Required)* | `due_date`, `end_date` | `YYYY-MM-DD` |
| `planned_hours` | `hours`, `estimated_hours` | Optional float `0..10000`, default `8.0` |
| `progress` | — | Optional int `0..100` (`"45.0"` tolerated), default `0`; coerced to `100` if `status == "completed"` |
| `dependencies` | `depends_on` | Optional list split on `;`, `\|`, or `,`; self-dependency rejected |

- **All-or-Nothing vs Partial Mode:** Default (`skip_invalid=false`) rejects the entire batch with HTTP 422 + row-indexed `CSVRowError`s if any row fails; `skip_invalid=true` inserts valid rows as long as `len(valid_tasks) >= 1`. Downloadable sample template available at `GET /api/v1/tasks/csv-template`.

### 5.5 Report Generation & Export Implementation (Item 15)
- **CSV Export (`GET /api/v1/reports/export/csv`, [analytics/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/router.py#L426-L473)):** Streams UTF-8 CSV (`pm_copilot_report.csv`) sorted descending by `effort_overrun_probability`, with columns: `task_code`, `title`, `project_name`, `assignee`, `status`, `priority`, `deadline`, `planned_hours`, `progress`, `is_overdue`, `days_remaining`, `effort_overrun_probability`, `risk_level`, `top_shap_driver`, `top_recommendation`. **Status: Implemented**.
- **PDF Export (`GET /api/v1/reports/export/pdf`, [analytics/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/router.py#L476-L526) + [report_pdf.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/report_pdf.py)):** Renders a multi-section A4 executive PDF (`fpdf2`, Helvetica, Latin-1 sanitized via `_ascii_safe`): (1) Portfolio & Schedule KPIs, (2) Methodological Notice & Model Limitations (**Hardcoded** metrics/text), (3) ML Risk Distribution, (4) Assignee Workload (`[:12]`), (5) Task Risk & Top SHAP Drivers (`[:18]`), (6) Project Corrective Recommendations (`[:8]`), and (7) Indexed Knowledge Documents (`[:10]`). **Status: Implemented** (with hardcoded limitations & row caps).
- **JSON Export ([ReportsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/ReportsPage.jsx#L93-L103)):** Client-side Blob export of `GET /api/v1/analytics/overview` JSON payload (`pm-copilot-analytics-YYYY-MM-DD.json`). **Status: Implemented**.

---

## 6. Consolidated Feature Classification Matrix

| Capability | Classification | Evidence |
| :--- | :--- | :--- |
| User Register / Login / Logout / JWT Revocation / Tenant Isolation | **Implemented** | [auth/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/auth/router.py), [dependencies.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/auth/dependencies.py) |
| Live MongoDB Atlas Persistence (`pm_copilot` cluster) | **Requires Testing** | [database.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/core/database.py); automated tests use [conftest.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/tests/conftest.py) `FakeDatabase` |
| Project CRUD + Cascade Task/Doc/Vector Delete | **Implemented** | [projects/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/projects/router.py), [ProjectsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/ProjectsPage.jsx) |
| Task CRUD, Filters, Overdue Detection & CSV Import/Template | **Implemented** | [tasks/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/tasks/router.py), [csv_parser.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/tasks/csv_parser.py), [TasksPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/TasksPage.jsx) |
| Dashboard KPIs, Progress/Status/Priority Charts & Due Lists | **Implemented** | [analytics/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/router.py), [DashboardPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/DashboardPage.jsx) |
| PDF Upload, Validation (`%PDF-`, 15MB, Non-Encrypted), Chunking & Inspection | **Implemented** | [parser.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/documents/parser.py), [documents/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/documents/router.py), [DocumentsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/DocumentsPage.jsx) |
| Hybrid RAG (`BM25Okapi` + ChromaDB `all-MiniLM-L6-v2` + RRF `k=60`) | **Implemented** | [retriever.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/retriever.py), [vector_store.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/vector_store.py) |
| RAG Search-Only Endpoint (`POST /api/v1/rag/search`) | **Partially Implemented** (Backend only; no UI) | [rag/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/router.py#L54), [client.js](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/api/client.js#L144) |
| Gemini Grounded Q&A & Insights w/ Fallback (`gemini-3.5-flash-lite`) | **Implemented** | [qa_service.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/rag/qa_service.py); UI badge on Documents page **Hardcoded** as `"Gemini 2.5 Flash"` |
| ML Overrun Prediction + SHAP Local/Global + What-If + Recommendations | **Implemented** / **Partially Implemented** (constant historical rate at runtime) | [ml/service.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/ml/service.py), [features.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/ml/features.py), [recommendations.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/xai/recommendations.py), [RiskAnalysisPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/RiskAnalysisPage.jsx) |
| Gantt Chart, Workload/Overdue/Risk Charts & PDF/CSV/JSON Exports | **Implemented** / **Hardcoded** (limitations text) | [analytics/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/router.py), [report_pdf.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/analytics/report_pdf.py), [GanttChart.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/components/GanttChart.jsx), [ReportsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/ReportsPage.jsx) |
| AI Copilot Chat w/ Persistent History, Quick Prompts & Context | **Partially Implemented** (single-turn LLM prompt; static `QUICK_PROMPTS`) | [chat/router.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/chat/router.py), [CopilotPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/CopilotPage.jsx) |
| Settings System Health, Account View & Live Gemini Verification | **Partially Implemented** (read-only; unhandled error on `/health` fail; verify skips fallback candidate) | [SettingsPage.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/pages/SettingsPage.jsx), [health.py](file:///Users/manogna/Desktop/Project-Management-Copilot/backend/app/api/health.py) |
| Editable Profile, Password Reset, Chat Clear, Dependency Arrows in Gantt, Scanned PDF OCR, Live Task `time_spent` Tracking | **Missing** | Absent across schemas, routers, and React views |
| Full Interactive Browser E2E Tests & Vitest CRUD Form Coverage | **Requires Testing** | [App.test.jsx](file:///Users/manogna/Desktop/Project-Management-Copilot/frontend/src/App.test.jsx) covers 5 route render specs; Dashboard/Projects/Tasks/Settings interactions & live Atlas flows are unverified end-to-end |
