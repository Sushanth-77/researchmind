---
title: ResearchMind
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
---

# ResearchMind

A grounded multi-agent research-paper analysis platform built on free-tier
tools: **Groq** (LLM inference with structured JSON mode), local
**sentence-transformers** (embeddings), **ChromaDB** (vector store with true
full-corpus BM25 + dense RRF hybrid retrieval), and **LangGraph**
(multi-agent orchestration).

Upload PDFs, ask grounded questions with page-level citations and explicit
refusal, extract structured metadata, compare multiple papers, generate
literature-review summaries, and query cross-paper entities (shared authors,
metrics, and corpus summary) — all from a single stateless Streamlit app ready
for **Hugging Face Spaces** (no Docker, no Neo4j, no uploaded PDFs saved to disk).

[![Tests](https://github.com/Sushanth-77/researchmind/actions/workflows/tests.yml/badge.svg)](https://github.com/Sushanth-77/researchmind/actions/workflows/tests.yml)

---

## Features

- **In-memory PDF ingestion** — parses PDFs via `io.BytesIO` (never writes
  uploaded PDFs to local disk) with boundary-aware chunking and `page_number`
  metadata
- **True hybrid RAG Q&A** — full-corpus BM25 + dense cosine search fused with
  Reciprocal Rank Fusion (RRF), explicit refusal when context is insufficient,
  and page-tagged chunk citations
- **Structured metadata extraction** — Pydantic-validated title, authors,
  methodology, dataset, and evaluation metrics using Groq's native JSON mode
  with retry/repair and caching
- **Multi-paper comparison** — per-paper filtered hybrid retrieval with clear
  cross-paper attribution and page provenance
- **Multi-agent orchestration** — Contextualizer, Planner, Extractor, QA,
  Analysis, Survey, and Entity/Graph agents compiled once via LangGraph
- **In-process entity queries** — shared authors, papers-by-metric, and corpus
  summary computed directly over cached metadata (replaces external Neo4j)
- **Multi-turn conversation memory** — follow-up questions resolved against
  chat history before routing
- **Cloud-friendly observability** — Groq call retry/backoff with structured
  JSON logging to `stdout` (no local log file leaks)
- **Optional FastAPI REST API** — still available in `src/researchmind/api/`
  for programmatic integrations (also updated to in-memory ingestion)
- **Optional MCP server** — install with `pip install -e ".[mcp]"` for local
  Claude Desktop stdio integration

## Architecture

```
PDF upload (BytesIO, in memory)
        │
        ▼
  page-tagged chunking ──→ ChromaDB (vectors) + BM25 (full corpus)
                                    │
                                    ▼ (RRF hybrid fusion)
                   LangGraph (compiled singleton) ──→ Groq (JSON mode)
                                    │
                                    ▼
                 Streamlit App (`app.py`, HF Spaces ready)
```

## Quick Start (Local)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

copy .env.example .env
# add your GROQ_API_KEY in .env

python app.py
```

## Deploy to Hugging Face Spaces (Free)

1. Create a new **Space** on Hugging Face with SDK set to **Gradio** (Blank template).
2. Push this repository (or upload the files).
3. In **Space Settings → Variables and secrets**, add:
   - `GROQ_API_KEY` = your Groq API key
4. Hugging Face automatically reads the YAML header in this `README.md`,
   installs `requirements.txt` (CPU-only PyTorch), and runs `app.py`.

> **Note:** On free Hugging Face Spaces, local ChromaDB/SQLite state lives on
> ephemeral storage and resets when the Space restarts. Uploaded PDFs themselves
> are never written to disk at all.

## Optional: Run Tests

```powershell
pytest tests/ -v
```
