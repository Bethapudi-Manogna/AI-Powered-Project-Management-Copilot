"""PDF validation, page-aware text extraction, preprocessing, and chunking."""

from dataclasses import dataclass
import hashlib
import io
import re
from typing import Iterable

from pypdf import PdfReader

MAX_PDF_BYTES = 15 * 1024 * 1024  # 15 MB
DEFAULT_CHUNK_WORDS = 200
DEFAULT_OVERLAP_WORDS = 40


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    page_number: int
    text: str
    word_count: int
    char_count: int


def tokenize_for_bm25(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens for BM25 indexing."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace and strip null bytes while preserving readability."""
    if not raw_text:
        return ""
    cleaned = raw_text.replace("\x00", " ")
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def validate_and_extract_pdf(raw_bytes: bytes, filename: str) -> tuple[list[ExtractedPage], str]:
    """Validate uploaded PDF bytes and extract text page-by-page.

    Returns (extracted_pages, sha256_hex). Raises ValueError on invalid input.
    """
    if not filename or not filename.lower().endswith(".pdf"):
        raise ValueError("Only .pdf files are supported.")
    if len(raw_bytes) == 0:
        raise ValueError("Uploaded PDF file is empty.")
    if len(raw_bytes) > MAX_PDF_BYTES:
        raise ValueError("PDF file exceeds the 15 MB upload limit.")
    if not raw_bytes.lstrip().startswith(b"%PDF-"):
        raise ValueError("Invalid PDF header; file does not appear to be a valid PDF.")

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF document: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError("Encrypted/password-protected PDFs are not supported.")

    pages: list[ExtractedPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = clean_extracted_text(page.extract_text() or "")
        except Exception:
            text = ""
        if text:
            pages.append(ExtractedPage(page_number=idx, text=text))

    if not pages:
        raise ValueError(
            "No extractable text found in PDF (scanned image-only PDFs require OCR)."
        )

    return pages, sha256_hex


def chunk_extracted_pages(
    pages: Iterable[ExtractedPage],
    *,
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[TextChunk]:
    """Split extracted pages into overlapping page-anchored word chunks."""
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words.")

    chunks: list[TextChunk] = []
    step = chunk_words - overlap_words
    chunk_counter = 0

    for page in pages:
        words = page.text.split()
        if not words:
            continue
        if len(words) <= chunk_words:
            chunk_text = " ".join(words)
            chunks.append(
                TextChunk(
                    chunk_index=chunk_counter,
                    page_number=page.page_number,
                    text=chunk_text,
                    word_count=len(words),
                    char_count=len(chunk_text),
                )
            )
            chunk_counter += 1
            continue

        start = 0
        while start < len(words):
            window = words[start : start + chunk_words]
            chunk_text = " ".join(window)
            chunks.append(
                TextChunk(
                    chunk_index=chunk_counter,
                    page_number=page.page_number,
                    text=chunk_text,
                    word_count=len(window),
                    char_count=len(chunk_text),
                )
            )
            chunk_counter += 1
            if start + chunk_words >= len(words):
                break
            start += step

    return chunks
