"""
Background ingestion logic invoked by the /papers/ingest endpoint.

Processes uploaded PDF bytes strictly in memory so no uploaded papers are
ever persisted on the server's local disk.
"""

from pathlib import Path
from typing import Optional

from researchmind.api import task_store
from researchmind.ingestion import ingest_pdf, ingest_pdf_bytes
from researchmind.vectorstore import store_chunks


def run_ingestion(
    task_id: str,
    pdf_path: Optional[Path] = None,
    *,
    pdf_bytes: Optional[bytes] = None,
    filename: Optional[str] = None,
) -> None:
    """
    Ingest a PDF (preferring in-memory bytes) and store its chunks, updating
    the task store with the outcome. Must not raise since FastAPI runs this
    in a background threadpool with no active request context.
    """
    try:
        if pdf_bytes is not None:
            if not filename:
                raise ValueError("filename is required when ingesting pdf_bytes.")
            chunks = ingest_pdf_bytes(pdf_bytes, source_file=filename)
        elif pdf_path is not None:
            chunks = ingest_pdf(pdf_path)
            pdf_path.unlink(missing_ok=True)
        else:
            raise ValueError("Either pdf_bytes or pdf_path must be provided.")

        store_chunks(chunks)
        task_store.mark_completed(task_id, chunks_created=len(chunks))
    except Exception as exc:
        task_store.mark_failed(task_id, error=str(exc))
