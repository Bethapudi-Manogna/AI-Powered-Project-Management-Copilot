# Production Deployment Guide — Vercel + Render + MongoDB Atlas

> **Status:** Production deployment manifests and backend/frontend hardening are committed on the `Feature` branch and ready for Render + Vercel rollout. Live public URLs and live smoke-test results below will be populated immediately once Render and Vercel deployments are authorized and completed.

---

## 1. Production Architecture

```text
User Browser
   │ HTTPS (SPA + Asset CDN)
   ▼
Vercel (React 18 + Vite Static SPA, frontend/)
   │ HTTPS REST API calls (VITE_API_BASE_URL)
   ▼
Render Web Service (Python 3.12 + FastAPI + Uvicorn, backend/)
   ├── LogisticRegression (v2) + SHAP LinearExplainer (effort_overrun_v2_bundle.joblib)
   ├── Hybrid RAG Retriever (BM25 + ChromaDB ONNX all-MiniLM-L6-v2 + RRF)
   ├── Google Gemini API (generative Q&A + extractive fallback)
   ├── MongoDB Atlas (users, revoked_tokens, projects, tasks, documents, document_chunks, chat_messages)
   └── ChromaDB Persistent Store + Automatic Re-hydration from MongoDB document_chunks
```

---

## 2. Deployment Configuration Files

- **Frontend (Vercel):**
  - `frontend/vercel.json`: Vite build configuration, SPA fallback rewrite (`/(.*) -> /index.html`) for all 8 routes (`/dashboard`, `/projects`, `/tasks`, `/documents`, `/copilot`, `/risk-analysis`, `/reports`, `/settings`), and HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).
  - `frontend/src/api/client.js`: Environment-based `resolveApiBase(VITE_API_BASE_URL)` normalizing `/api/v1` + automatic single cold-start retry for idempotent `GET` requests on transient `502`/`504`/network wakeup delays.
  - `frontend/.env.example`: Documents public `VITE_API_BASE_URL` only (no backend credentials).
- **Backend (Render):**
  - `render.yaml`: Render Blueprint targeting branch `Feature` with `rootDir: backend`, `buildCommand` installing `requirements-render.txt` and pre-warming ChromaDB's ONNX embedding cache, `startCommand: uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1`, and `healthCheckPath: /api/v1/health`.
  - `backend/.python-version`: Pins Python `3.12.8`.
  - `backend/requirements-render.txt`: Matches production runtime dependencies while excluding offline training-only `xgboost` wheel bloat to reduce Linux slug size and build memory.
  - `backend/ml_artifacts/effort_overrun_v2_bundle.joblib`: 89 KB production bundle tracked explicitly in Git (`.gitignore` exception) so Render clones include it without modifying research/training artifacts.
  - `backend/app/core/rate_limit.py`: Sliding-window IP rate limiter (`RATE_LIMIT_REQUESTS_PER_MINUTE=120`, `RATE_LIMIT_AUTH_PER_MINUTE=30` on auth & upload endpoints) returning HTTP `429` with `Retry-After`.
  - `backend/app/rag/vector_store.py` & `backend/app/rag/retriever.py`: Persistent ChromaDB (`CHROMA_PERSIST_DIR`) with automatic MongoDB-backed re-hydration (`sync_missing_from_db`) so ephemeral container restarts restore ChromaDB vectors transparently without disabling RAG or changing Hybrid RRF retrieval methodology.

---

## 3. Environment Variables (Names Only — Never Commit Values)

### Render Backend (`pm-copilot-backend`)

| Variable | Purpose | Notes |
| --- | --- | --- |
| `ENVIRONMENT` | Runtime mode | Set to `production` (enforces non-default `JWT_SECRET_KEY` check on startup) |
| `PYTHON_VERSION` | Python interpreter pin | `3.12.8` |
| `APP_VERSION` | API & health version | `0.7.0` |
| `MONGODB_URI` | MongoDB Atlas SRV string | Store in Render Secret Env Vars (`mongodb+srv://...`) |
| `MONGODB_DB_NAME` | Target Atlas database | `pm_copilot` |
| `JWT_SECRET_KEY` | Signing secret for HS256 JWTs | Strong 64+ char random secret (Render `generateValue: true` or secret var) |
| `GEMINI_API_KEY` | Google Gemini API key | Store in Render Secret Env Vars |
| `CORS_ORIGINS` | Allowed browser origins | Exact deployed Vercel origin (`https://<your-app>.vercel.app`), comma-separated or JSON array |
| `CORS_ORIGIN_REGEX` | Optional preview domain regex | Optional e.g. `https://.*\.vercel\.app` |
| `CHROMA_PERSIST_DIR` | Local ChromaDB directory | `/tmp/chroma_db` (Free tier) or `/var/data/chroma_db` (Paid Render Persistent Disk) |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` | Native thread cap | `1` (prevents excess OpenBLAS/ONNX memory arenas) |
| `TOKENIZERS_PARALLELISM`, `MPLCONFIGDIR` | Cache & thread safety | `false`, `/tmp/matplotlib` |
| `RATE_LIMIT_REQUESTS_PER_MINUTE`, `RATE_LIMIT_AUTH_PER_MINUTE` | API rate limits | `120` general, `30` auth/upload |

### Vercel Frontend (`frontend/`)

| Variable | Purpose | Notes |
| --- | --- | --- |
| `VITE_API_BASE_URL` | Public Render backend URL | e.g. `https://pm-copilot-backend.onrender.com/api/v1` (public URL only; zero secrets) |

> **MongoDB Atlas Network Access Note:** Because Render Free/Starter outbound IPs are dynamic, MongoDB Atlas Network Access must allow Render's outbound IPs or `0.0.0.0/0` (secured via strong Atlas SCRAM-SHA-256 credentials + TLS).

---

## 4. Resource Footprint, Hosting Costs & Free-Tier Limitations

### Measured Backend Memory Benchmark (Single Process, Python 3.12)

| Stage / Operation | Peak RSS (`resource.getrusage`) |
| --- | --- |
| App startup + FastAPI + routers | `271.28 MB` – `290.45 MB` |
| LogisticRegression (v2) + SHAP LinearExplainer | `357.06 MB` |
| PDF extraction + ChromaDB ONNX (`all-MiniLM-L6-v2`) upsert/query | `483.95 MB` – `485.96 MB` |

### Hosting Options & Estimated Monthly Costs

| Component | Free Option | Paid Recommended Production Option | Limitations & Trade-Offs |
| --- | --- | --- | --- |
| **Vercel (Frontend)** | Hobby `$0/mo` | Pro `$20/mo` (optional) | `100 GB` bandwidth/mo; commercial terms apply on Pro |
| **Render (Backend)** | Free `$0/mo` (`512 MB RAM`) | **Standard `$25/mo` (`2 GB RAM`, 1 CPU)** *(note: Starter `$7/mo` still has only `512 MB RAM`)* | **RAM:** App peaks at `483.95 MB`, leaving only `~28 MB` headroom under `512 MB` (risk of OOM on large/concurrent PDF uploads). **Sleep & Disk:** Free tier sleeps after 15 min idle (~30–60s cold start) and uses ephemeral disk (mitigated by MongoDB `document_chunks` auto-rehydration). Persistent Disk `$0.25/GB/mo` requires paid tier. |
| **MongoDB Atlas** | M0 Shared `$0/mo` | M2/M10+ as needed | `512 MB` storage; ensure cluster is unpaused and Atlas Network Access allows Render outbound connections |
| **Gemini API** | Free tier quota | Pay-as-you-go API billing | Rate-limited on free tier; backend automatically falls back to grounded extractive evidence on errors |

---

## 5. GitHub Automatic Deployment Workflow

1. Push verified changes to the `Feature` branch (`https://github.com/Bethapudi-Manogna/AI-Powered-Project-Management-Copilot`, branch `Feature`). Do **not** merge into `main`.
2. **Render Web Service (`pm-copilot-backend`):** Connected to branch `Feature`, `rootDir: backend`, `autoDeploy: true`. Every push to `Feature` triggers `requirements-render.txt` install, health-check verification at `/api/v1/health`, and zero-downtime swap.
3. **Vercel Project (`pm-copilot-frontend`):** Connected to branch `Feature`, `Root Directory: frontend`, Framework `Vite`. Every push to `Feature` builds `frontend/dist` and updates the live production URL.

---

## 6. Deployed Endpoints & Live Verification Status

- **Vercel Frontend URL:** *Pending interactive Vercel import & authorization*
- **Render Backend URL:** *Pending interactive Render Blueprint/Web Service creation & secret entry*
- **Backend Health Check URL:** `<render-backend-url>/api/v1/health`

### Backup, Recovery & Troubleshooting

- **MongoDB Backup:** Export collections (`users`, `projects`, `tasks`, `documents`, `document_chunks`, `chat_messages`) via `mongodump` or Atlas Cloud Backups before major schema changes. Because `document_chunks` stores extracted PDF chunk text + metadata, ChromaDB semantic indexes recover automatically on restart via `VectorStoreManager.sync_missing_from_db`.
- **Cold Start (Render Free Tier):** Initial `GET` requests after 15 min idle may wait 30–60s while Uvicorn starts; `frontend/src/api/client.js` automatically retries `GET` `502`/`504`/network wakeups once before showing an actionable message.
- **503 Database Error:** Check MongoDB Atlas Network Access IP allowlist (`0.0.0.0/0` for Render dynamic egress) and confirm the Atlas M0 cluster is active (not paused).
- **CORS Error:** Verify `CORS_ORIGINS` on Render matches the exact `https://...vercel.app` origin without a trailing slash mismatch.
