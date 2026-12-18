# System Architecture (Phase 6 — Full Application)

## Overview

The **AI-Powered Project Management Copilot** is a modular full-stack web application designed for reproducible ML/XAI and Hybrid RAG research.

```mermaid
flowchart TB
    subgraph Client["Frontend (React 18 + Vite 6)"]
        UI_Auth["JWT Auth (Login / Register)"]
        UI_Dash["Dashboard KPIs & Charts"]
        UI_Proj["Projects & Tasks + CSV Upload"]
        UI_Risk["Risk Analysis (ML + SHAP + What-If)"]
        UI_Docs["Documents & Hybrid RAG Q&A"]
        UI_Chat["Integrated AI Copilot"]
        UI_Rep["Analytics, Gantt Chart & PDF/CSV Reports"]
    end

    subgraph API["Backend (FastAPI · Python 3.12)"]
        Auth["auth/ (JWT HS256, Argon2, TTL revocation)"]
        Proj["projects/ & tasks/ (CRUD + CSV validator)"]
        ML["ml/ & xai/ (v2 Effort-Overrun + SHAP + Mitigations)"]
        Docs["documents/ (pypdf page-aware chunker)"]
        RAG["rag/ (BM25Okapi + ChromaDB + RRF + Gemini Q&A)"]
        Chat["chat/ (Dashboard + ML + SHAP + RAG Orchestrator)"]
        Rep["analytics/ (Overview, Gantt Timeline, PDF/CSV Export)"]
    end

    subgraph Storage["Persistence & Artifacts"]
        Mongo[("MongoDB Atlas (pm_copilot)\nusers, revoked_tokens, projects,\ntasks, documents, document_chunks, chat_messages")]
        Chroma[("ChromaDB PersistentClient\nall-MiniLM-L6-v2 ONNX Vectors")]
        Artifacts[("ML Artifacts\neffort_overrun_v2_bundle.joblib\n(v1 preserved separately)")]
    end

    Client -->|REST JSON + Bearer JWT| API
    Auth --> Mongo
    Proj --> Mongo
    ML --> Artifacts
    ML --> Mongo
    Docs --> Mongo
    Docs --> Chroma
    RAG --> Mongo
    RAG --> Chroma
    Chat --> Mongo
    Chat --> RAG
    Chat --> ML
    Rep --> Mongo
    Rep --> ML
```

## Key Design Properties
- **Strict User & Project Isolation:** All MongoDB queries filter by `owner_id`, and ChromaDB queries enforce `{"$and": [{"owner_id": ...}, {"project_id": ...}]}` metadata filters.
- **Zero-Leakage ML Parity:** Both offline training (`train_josse_v2.py`) and live API inference (`app/ml/service.py`) share `app/ml/features.py` (`FEATURE_NAMES_V2`).
- **Transparent Scientific Reporting:** ML predictions explicitly target **effort overrun** (`Time Spent > Original Estimate`) rather than calendar deadline slippage, and display model limitations (`ROC-AUC=0.6138`, `PR-AUC=0.4220`, `FPR=0.7072`).
- **Flexible Retrieval Modes:** BM25, Semantic (ChromaDB), and Hybrid RRF (`k=60`) are all retained and surfaced neutrally alongside empirical benchmark metrics.
