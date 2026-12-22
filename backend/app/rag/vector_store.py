"""ChromaDB persistent vector store manager with MongoDB-backed re-hydration."""

from functools import lru_cache
import logging
import os
from pathlib import Path
from typing import Any

import chromadb

from app.core.config import get_settings

logger = logging.getLogger(__name__)
BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CHROMA_DIR = BACKEND_DIR / "chroma_db"
COLLECTION_NAME = "pm_copilot_chunks"


class VectorStoreManager:
    """Wraps a ChromaDB PersistentClient collection with metadata-scoped operations."""

    def __init__(self, persist_dir: Path | None = None, in_memory: bool = False) -> None:
        if in_memory:
            self._client = chromadb.Client()
        else:
            env_dir = (persist_dir or get_settings().CHROMA_PERSIST_DIR or "").strip() if persist_dir is None else str(persist_dir)
            target = Path(env_dir) if env_dir else DEFAULT_CHROMA_DIR
            target.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(target))
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        *,
        chunk_ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Index chunk texts and metadata into ChromaDB."""
        if not chunk_ids:
            return
        self._collection.upsert(
            ids=chunk_ids,
            documents=texts,
            metadatas=metadatas,
        )

    def count(self) -> int:
        """Return total indexed vector count in the active ChromaDB collection."""
        return int(self._collection.count())

    def missing_ids(self, chunk_ids: list[str]) -> set[str]:
        """Return subset of chunk_ids not currently present in ChromaDB."""
        if not chunk_ids:
            return set()
        if self._collection.count() == 0:
            return set(chunk_ids)
        existing = self._collection.get(ids=chunk_ids, include=[])
        present = set(existing.get("ids") or [])
        return set(chunk_ids) - present

    async def sync_missing_from_db(
        self,
        db: Any,
        *,
        owner_id: str | None = None,
        project_id: str | None = None,
    ) -> int:
        """Re-hydrate ChromaDB vectors from persisted MongoDB document_chunks if any are missing."""
        if db is None:
            return 0
        query: dict[str, Any] = {}
        if owner_id:
            query["owner_id"] = owner_id
        if project_id:
            query["project_id"] = project_id

        chunk_docs = await db["document_chunks"].find(query).to_list(None)
        if not chunk_docs:
            return 0

        all_ids = [doc["chunk_id"] for doc in chunk_docs]
        needed_ids = self.missing_ids(all_ids)
        if not needed_ids:
            return 0

        to_upsert = [doc for doc in chunk_docs if doc["chunk_id"] in needed_ids]
        batch_size = 64
        for start in range(0, len(to_upsert), batch_size):
            batch = to_upsert[start : start + batch_size]
            self.add_chunks(
                chunk_ids=[d["chunk_id"] for d in batch],
                texts=[d["text"] for d in batch],
                metadatas=[
                    {
                        "document_id": d["document_id"],
                        "owner_id": d["owner_id"],
                        "project_id": d["project_id"],
                        "filename": d["filename"],
                        "page_number": int(d["page_number"]),
                        "chunk_index": int(d["chunk_index"]),
                    }
                    for d in batch
                ],
            )
        logger.info("Re-hydrated %d ChromaDB vector chunk(s) from MongoDB.", len(to_upsert))
        return len(to_upsert)

    def delete_document_chunks(self, document_id: str, owner_id: str) -> None:
        """Remove all vector entries belonging to a document and owner."""
        self._collection.delete(
            where={
                "$and": [
                    {"document_id": document_id},
                    {"owner_id": owner_id},
                ]
            }
        )

    def delete_project_chunks(self, project_id: str, owner_id: str) -> None:
        """Remove all vector entries belonging to a deleted project."""
        self._collection.delete(
            where={
                "$and": [
                    {"project_id": project_id},
                    {"owner_id": owner_id},
                ]
            }
        )

    def query(
        self,
        *,
        query_text: str,
        owner_id: str,
        project_id: str | None = None,
        n_results: int = 10,
    ) -> list[dict[str, Any]]:
        """Query ChromaDB with strict owner_id and optional project_id metadata filtering."""
        if not query_text.strip() or n_results <= 0:
            return []

        where_filter: dict[str, Any]
        if project_id:
            where_filter = {
                "$and": [
                    {"owner_id": owner_id},
                    {"project_id": project_id},
                ]
            }
        else:
            where_filter = {"owner_id": owner_id}

        total_count = self._collection.count()
        if total_count == 0:
            return []

        result = self._collection.query(
            query_texts=[query_text],
            n_results=min(n_results, total_count),
            where=where_filter,
        )
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for rank, (cid, doc_text, meta, dist) in enumerate(
            zip(ids, docs, metas, distances), start=1
        ):
            similarity = max(0.0, 1.0 - float(dist))
            hits.append(
                {
                    "chunk_id": cid,
                    "text": doc_text,
                    "metadata": meta or {},
                    "rank": rank,
                    "score": round(similarity, 5),
                }
            )
        return hits


@lru_cache
def get_vector_store() -> VectorStoreManager:
    """Return cached VectorStoreManager singleton configured from CHROMA_PERSIST_DIR."""
    persist_path = (os.environ.get("CHROMA_PERSIST_DIR") or get_settings().CHROMA_PERSIST_DIR or "").strip()
    return VectorStoreManager(persist_dir=Path(persist_path) if persist_path else None)
