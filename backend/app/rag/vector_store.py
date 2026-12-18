"""ChromaDB persistent vector store manager for semantic document retrieval."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb

BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CHROMA_DIR = BACKEND_DIR / "chroma_db"
COLLECTION_NAME = "pm_copilot_chunks"


class VectorStoreManager:
    """Wraps a ChromaDB PersistentClient collection with metadata-scoped operations."""

    def __init__(self, persist_dir: Path | None = None, in_memory: bool = False) -> None:
        if in_memory:
            self._client = chromadb.Client()
        else:
            target = persist_dir or DEFAULT_CHROMA_DIR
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
            # Cosine distance -> similarity in [0, 1]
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
    """Return cached VectorStoreManager singleton."""
    return VectorStoreManager()
