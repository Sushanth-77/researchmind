"""
Semantic + keyword hybrid retrieval over the Chroma vector store.

Runs BOTH dense cosine similarity search and BM25 keyword search over the
full scoped corpus (whole collection or single source_file), then fuses the
two ranked candidate lists using Reciprocal Rank Fusion (RRF). Running BM25
over the full corpus (not just the top vector hits) ensures exact terms,
acronyms, numbers, and metric names that embeddings miss can still surface.
"""

import re
from dataclasses import dataclass
from typing import Optional

from rank_bm25 import BM25Okapi

from researchmind.embeddings import embed_texts
from researchmind.vectorstore import get_collection

DEFAULT_TOP_K = 5
OVERSAMPLE_FACTOR = 4
RRF_K = 60  # standard Reciprocal Rank Fusion smoothing constant


@dataclass
class RetrievedChunk:
    """A chunk returned from retrieval, with optional page provenance."""

    text: str
    source_file: str
    chunk_index: int
    distance: float
    page_number: Optional[int] = None


def _tokenize(text: str) -> list[str]:
    """Simple lowercase word tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


def _chunk_id(chunk: RetrievedChunk) -> tuple[str, int]:
    return (chunk.source_file, chunk.chunk_index)


def _rrf_fuse(
    vector_candidates: list[RetrievedChunk],
    bm25_candidates: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    """Fuse dense and BM25 rankings using Reciprocal Rank Fusion (RRF)."""
    scores: dict[tuple[str, int], float] = {}
    by_id: dict[tuple[str, int], RetrievedChunk] = {}

    for rank, chunk in enumerate(vector_candidates):
        cid = _chunk_id(chunk)
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        by_id.setdefault(cid, chunk)

    for rank, chunk in enumerate(bm25_candidates):
        cid = _chunk_id(chunk)
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        by_id.setdefault(cid, chunk)

    ranked_ids = sorted(scores.keys(), key=lambda cid: -scores[cid])
    return [by_id[cid] for cid in ranked_ids[:top_k]]


def _bm25_rank_corpus(
    query: str,
    documents: list[str],
    metadatas: list[dict],
    pool_size: int,
) -> list[RetrievedChunk]:
    """Score the full scoped corpus with BM25 and return top pool_size chunks."""
    if not documents:
        return []

    tokenized_corpus = [_tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(_tokenize(query))

    ranked_indices = sorted(
        range(len(documents)), key=lambda i: -bm25_scores[i]
    )[:pool_size]

    return [
        RetrievedChunk(
            text=documents[i],
            source_file=metadatas[i]["source_file"],
            chunk_index=metadatas[i]["chunk_index"],
            distance=1.0,
            page_number=metadatas[i].get("page_number"),
        )
        for i in ranked_indices
        if bm25_scores[i] > 0
    ]


def _retrieve_hybrid(
    query: str,
    top_k: int,
    source_file: Optional[str] = None,
) -> list[RetrievedChunk]:
    """Shared true-hybrid retrieval path for global and single-paper queries."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    collection = get_collection()
    where = {"source_file": source_file} if source_file is not None else None

    if where is not None:
        all_items = collection.get(where=where, include=["documents", "metadatas"])
        if not all_items["ids"]:
            raise ValueError(f"No chunks found for source_file: {source_file}")
    else:
        if collection.count() == 0:
            raise ValueError("Vector store is empty. Ingest and store a paper before retrieving.")
        all_items = collection.get(include=["documents", "metadatas"])

    total_docs = len(all_items["ids"])
    pool_size = min(top_k * OVERSAMPLE_FACTOR, total_docs)
    query_embedding = embed_texts([query])[0]

    query_kwargs = {"query_embeddings": [query_embedding], "n_results": pool_size}
    if where is not None:
        query_kwargs["where"] = where

    results = collection.query(**query_kwargs)
    vector_candidates = [
        RetrievedChunk(
            text=doc,
            source_file=meta["source_file"],
            chunk_index=meta["chunk_index"],
            distance=dist,
            page_number=meta.get("page_number"),
        )
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]

    bm25_candidates = _bm25_rank_corpus(
        query,
        all_items["documents"],
        all_items["metadatas"],
        pool_size=pool_size,
    )

    if not bm25_candidates:
        return vector_candidates[:top_k]

    return _rrf_fuse(vector_candidates, bm25_candidates, top_k=top_k)


def retrieve(query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
    """
    Retrieve the top_k most relevant chunks across the entire collection
    using true hybrid (dense + full-corpus BM25) RRF ranking.
    """
    return _retrieve_hybrid(query, top_k=top_k, source_file=None)


def retrieve_from_source(
    query: str, source_file: str, top_k: int = DEFAULT_TOP_K
) -> list[RetrievedChunk]:
    """
    Retrieve the top_k most relevant chunks restricted to a single paper
    using true hybrid (dense + full-paper BM25) RRF ranking.
    """
    return _retrieve_hybrid(query, top_k=top_k, source_file=source_file)
