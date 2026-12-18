"""Pydantic schemas for PDF document upload, chunking, and management."""

from datetime import datetime

from pydantic import BaseModel


class DocumentChunkPreview(BaseModel):
    chunk_id: str
    page_number: int
    chunk_index: int
    char_count: int
    text: str


class DocumentResponse(BaseModel):
    id: str
    owner_id: str
    project_id: str
    project_name: str = ""
    filename: str
    file_size_bytes: int
    sha256: str
    page_count: int
    chunk_count: int
    created_at: datetime


class DocumentDetailResponse(DocumentResponse):
    chunks_preview: list[DocumentChunkPreview]
