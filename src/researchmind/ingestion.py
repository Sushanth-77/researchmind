"""
PDF ingestion and chunking.

Supports both in-memory PDF bytes (for stateless web deployment where uploaded
files are never written to disk) and file paths (for CLI/tests). Extracts text
per page so chunks carry page-level provenance metadata, and splits along
paragraph/sentence boundaries where possible instead of cutting mid-word.
"""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pypdf import PdfReader

DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 100


@dataclass
class Chunk:
    """A single chunk of extracted text with tracking metadata."""

    text: str
    chunk_index: int
    source_file: str
    page_number: Optional[int] = None


def _split_with_boundaries(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """
    Split text into overlapping chunks, preferring paragraph, newline,
    sentence, or whitespace boundaries over cutting mid-word.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size})."
        )

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            window = text[start:end]
            split_at = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                pos = window.rfind(sep)
                if pos > chunk_size // 2:
                    split_at = start + pos + len(sep)
                    break
            if split_at != -1:
                end = split_at

        chunk_str = text[start:end].strip()
        if chunk_str:
            chunks.append(chunk_str)

        if end >= text_length:
            break

        next_start = end - chunk_overlap
        start = next_start if next_start > start else end

    return chunks


def extract_pages_from_bytes(pdf_bytes: bytes, source_name: str = "uploaded.pdf") -> list[tuple[int, str]]:
    """
    Extract (1-based page_number, text) pairs from raw PDF bytes in memory.

    Raises:
        ValueError: if pdf_bytes is empty or contains no extractable text.
    """
    if not pdf_bytes:
        raise ValueError(f"PDF '{source_name}' is empty.")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append((page_num, page_text))

    if not pages:
        raise ValueError(
            f"No extractable text found in {source_name}. "
            f"It may be a scanned/image-only PDF with no OCR layer."
        )

    return pages


def extract_text(pdf_path: Path) -> str:
    """
    Extract raw text from a PDF file on disk, concatenating all pages.

    Raises:
        FileNotFoundError: if pdf_path does not exist.
        ValueError: if the PDF has no extractable text.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = extract_pages_from_bytes(pdf_path.read_bytes(), source_name=str(pdf_path))
    return "\n".join(text for _, text in pages).strip()


def chunk_text(
    text: str,
    source_file: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    page_number: Optional[int] = None,
) -> list[Chunk]:
    """
    Split text into overlapping chunks with boundary-aware splitting.
    """
    pieces = _split_with_boundaries(text, chunk_size, chunk_overlap)
    return [
        Chunk(text=piece, chunk_index=idx, source_file=source_file, page_number=page_number)
        for idx, piece in enumerate(pieces)
    ]


def ingest_pdf_bytes(
    pdf_bytes: bytes,
    source_file: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Full in-memory ingestion pipeline: PDF bytes -> list of chunks with page numbers.
    Never writes the uploaded PDF to disk.
    """
    pages = extract_pages_from_bytes(pdf_bytes, source_name=source_file)
    chunks: list[Chunk] = []
    index = 0

    for page_num, page_text in pages:
        pieces = _split_with_boundaries(page_text, chunk_size, chunk_overlap)
        for piece in pieces:
            chunks.append(
                Chunk(
                    text=piece,
                    chunk_index=index,
                    source_file=source_file,
                    page_number=page_num,
                )
            )
            index += 1

    return chunks


def ingest_pdf(
    pdf_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Full ingestion pipeline from a local PDF path -> list of page-tagged chunks."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    return ingest_pdf_bytes(
        pdf_path.read_bytes(),
        source_file=pdf_path.name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
