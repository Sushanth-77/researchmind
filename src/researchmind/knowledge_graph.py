"""
Lightweight in-process knowledge index over extracted PaperMetadata.

Replaces the external Neo4j server requirement while preserving the exact
same public API (`find_shared_authors`, `find_papers_by_metric`,
`get_graph_summary`, etc.). Because the structural queries operate over
paper/author/methodology/dataset/metric metadata that Phase 2 already
extracts and caches in `kv_store`, running a separate graph database server
was unnecessary overhead for cloud deployment.
"""

from collections import defaultdict

from researchmind.metadata_extraction import extract_metadata
from researchmind.schemas import NOT_SPECIFIED
from researchmind.vectorstore import list_source_files


def close_driver() -> None:
    """No-op kept for backward compatibility (no external DB driver)."""


def ensure_constraints() -> None:
    """No-op kept for backward compatibility (no external DB schema)."""


def _load_all_metadata() -> list[tuple[str, dict]]:
    """Return (source_file, metadata_dict) for every ingested paper."""
    items: list[tuple[str, dict]] = []
    for source_file in list_source_files():
        meta = extract_metadata(source_file)
        items.append((source_file, meta.model_dump()))
    return items


def populate_graph_for_paper(source_file: str) -> dict:
    """Extract (and cache) structured metadata for a single paper."""
    metadata = extract_metadata(source_file)
    return {
        "source_file": source_file,
        "title": metadata.title,
        "authors": metadata.authors,
        "methodology": metadata.methodology,
        "dataset": metadata.dataset,
        "evaluation_metrics": metadata.evaluation_metrics,
    }


def populate_graph_for_all_papers() -> list[dict]:
    """Extract (and cache) structured metadata for every ingested paper."""
    return [populate_graph_for_paper(sf) for sf in list_source_files()]


def find_shared_authors() -> list[dict]:
    """Find authors who appear on more than one ingested paper."""
    author_to_papers: dict[str, list[str]] = defaultdict(list)
    for source_file, meta in _load_all_metadata():
        for author in meta.get("authors") or []:
            cleaned = author.strip()
            if cleaned and source_file not in author_to_papers[cleaned]:
                author_to_papers[cleaned].append(source_file)

    return [
        {"author": author, "papers": papers}
        for author, papers in sorted(author_to_papers.items())
        if len(papers) > 1
    ]


def find_papers_by_metric(metric_keyword: str) -> list[str]:
    """Find papers evaluated using a metric matching metric_keyword (case-insensitive)."""
    needle = metric_keyword.strip().lower()
    if not needle:
        return []

    matches: list[str] = []
    for source_file, meta in _load_all_metadata():
        metrics = meta.get("evaluation_metrics") or []
        if any(needle in m.lower() for m in metrics):
            matches.append(source_file)
    return matches


def get_graph_summary() -> dict:
    """Return a count of distinct entities across all ingested papers."""
    authors: set[str] = set()
    methodologies: set[str] = set()
    datasets: set[str] = set()
    metrics: set[str] = set()

    items = _load_all_metadata()
    for _, meta in items:
        for a in meta.get("authors") or []:
            if a.strip():
                authors.add(a.strip().lower())
        meth = (meta.get("methodology") or "").strip()
        if meth and meth != NOT_SPECIFIED:
            methodologies.add(meth.lower())
        ds = (meta.get("dataset") or "").strip()
        if ds and ds != NOT_SPECIFIED:
            datasets.add(ds.lower())
        for m in meta.get("evaluation_metrics") or []:
            if m.strip():
                metrics.add(m.strip().lower())

    return {
        "papers": len(items),
        "authors": len(authors),
        "methodologies": len(methodologies),
        "datasets": len(datasets),
        "metrics": len(metrics),
    }
