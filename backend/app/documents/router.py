"""Document upload, inspection, listing, and deletion routes."""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from app.auth.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.utils import get_owned_project, parse_object_id, utc_now
from app.documents.parser import chunk_extracted_pages, tokenize_for_bm25, validate_and_extract_pdf
from app.documents.schemas import (
    DocumentChunkPreview,
    DocumentDetailResponse,
    DocumentResponse,
)
from app.rag.vector_store import VectorStoreManager, get_vector_store

router = APIRouter(prefix="/documents", tags=["documents"])


async def _get_owned_document(db: Any, doc_id: str, owner_id: str) -> dict[str, Any]:
    oid = parse_object_id(doc_id, "document")
    doc = await db["documents"].find_one({"_id": oid})
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    if doc.get("owner_id") != owner_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this document.",
        )
    return doc


def _serialize_doc(doc: dict[str, Any], project_names: dict[str, str]) -> DocumentResponse:
    return DocumentResponse(
        id=str(doc["_id"]),
        owner_id=doc["owner_id"],
        project_id=doc["project_id"],
        project_name=project_names.get(doc["project_id"], doc.get("project_name", "")),
        filename=doc["filename"],
        file_size_bytes=int(doc["file_size_bytes"]),
        sha256=doc["sha256"],
        page_count=int(doc["page_count"]),
        chunk_count=int(doc["chunk_count"]),
        created_at=doc["created_at"],
    )


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    project_id: str | None = Query(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> list[DocumentResponse]:
    """List uploaded PDF documents owned by the authenticated user."""
    owner_id = current_user["id"]
    query: dict[str, Any] = {"owner_id": owner_id}
    if project_id:
        await get_owned_project(db, project_id, owner_id)
        query["project_id"] = project_id

    docs = await db["documents"].find(query).sort("created_at", -1).to_list(None)
    projects = await db["projects"].find({"owner_id": owner_id}).to_list(None)
    names = {str(p["_id"]): p["name"] for p in projects}
    return [_serialize_doc(d, names) for d in docs]


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_pdf_document(
    project_id: str = Query(..., description="Project ID to attach this PDF document to."),
    file: UploadFile = File(...),
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Any = Depends(get_db),
    vector_store: VectorStoreManager = Depends(get_vector_store),
) -> DocumentResponse:
    """Validate, extract text, chunk, and index an uploaded PDF into MongoDB + ChromaDB."""
    owner_id = current_user["id"]
    project = await get_owned_project(db, project_id, owner_id)

    raw_bytes = await file.read()
    max_pdf_bytes = settings.MAX_PDF_UPLOAD_MB * 1024 * 1024
    if len(raw_bytes) > max_pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"PDF file exceeds the {settings.MAX_PDF_UPLOAD_MB} MB upload limit.",
        )
    safe_filename = Path(file.filename or "document.pdf").name

    try:
        pages, sha256_hex = validate_and_extract_pdf(raw_bytes, safe_filename)
        chunks = chunk_extracted_pages(pages)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Document produced zero indexable text chunks.",
        )

    now = utc_now()
    doc_record: dict[str, Any] = {
        "owner_id": owner_id,
        "project_id": project_id,
        "project_name": project["name"],
        "filename": safe_filename,
        "file_size_bytes": len(raw_bytes),
        "sha256": sha256_hex,
        "page_count": len(pages),
        "chunk_count": len(chunks),
        "created_at": now,
    }
    insert_res = await db["documents"].insert_one(doc_record)
    doc_id = str(insert_res.inserted_id)
    doc_record["_id"] = insert_res.inserted_id

    mongo_chunks: list[dict[str, Any]] = []
    chroma_ids: list[str] = []
    chroma_texts: list[str] = []
    chroma_metas: list[dict[str, Any]] = []

    for ch in chunks:
        chunk_id = f"{doc_id}:p{ch.page_number}:c{ch.chunk_index}"
        mongo_chunks.append(
            {
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "owner_id": owner_id,
                "project_id": project_id,
                "filename": safe_filename,
                "page_number": ch.page_number,
                "chunk_index": ch.chunk_index,
                "char_count": ch.char_count,
                "word_count": ch.word_count,
                "text": ch.text,
                "tokens": tokenize_for_bm25(ch.text),
                "created_at": now,
            }
        )
        chroma_ids.append(chunk_id)
        chroma_texts.append(ch.text)
        chroma_metas.append(
            {
                "document_id": doc_id,
                "owner_id": owner_id,
                "project_id": project_id,
                "filename": safe_filename,
                "page_number": int(ch.page_number),
                "chunk_index": int(ch.chunk_index),
            }
        )

    await db["document_chunks"].insert_many(mongo_chunks)
    vector_store.add_chunks(
        chunk_ids=chroma_ids,
        texts=chroma_texts,
        metadatas=chroma_metas,
    )

    return _serialize_doc(doc_record, {project_id: project["name"]})


@router.get("/{doc_id}", response_model=DocumentDetailResponse)
async def get_document_detail(
    doc_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> DocumentDetailResponse:
    """Inspect document metadata and extracted page-anchored chunks."""
    owner_id = current_user["id"]
    doc = await _get_owned_document(db, doc_id, owner_id)
    chunk_docs = (
        await db["document_chunks"]
        .find({"owner_id": owner_id, "document_id": doc_id})
        .sort("chunk_index", 1)
        .to_list(None)
    )
    previews = [
        DocumentChunkPreview(
            chunk_id=c["chunk_id"],
            page_number=int(c["page_number"]),
            chunk_index=int(c["chunk_index"]),
            char_count=int(c["char_count"]),
            text=c["text"],
        )
        for c in chunk_docs
    ]
    base = _serialize_doc(doc, {doc["project_id"]: doc.get("project_name", "")})
    return DocumentDetailResponse(**base.model_dump(), chunks_preview=previews)


@router.delete("/{doc_id}", status_code=status.HTTP_200_OK)
async def delete_document(
    doc_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
    vector_store: VectorStoreManager = Depends(get_vector_store),
) -> dict[str, Any]:
    """Delete a PDF document, its MongoDB chunks, and its ChromaDB vectors."""
    owner_id = current_user["id"]
    doc = await _get_owned_document(db, doc_id, owner_id)
    del_chunks = await db["document_chunks"].delete_many(
        {"owner_id": owner_id, "document_id": doc_id}
    )
    await db["documents"].delete_one({"_id": doc["_id"], "owner_id": owner_id})
    vector_store.delete_document_chunks(document_id=doc_id, owner_id=owner_id)
    return {
        "message": "Document deleted successfully.",
        "deleted_chunks_count": del_chunks.deleted_count,
    }
