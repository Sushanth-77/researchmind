"""
ResearchMind Gradio frontend (Hugging Face Spaces ready).

Runs the ResearchMind LangGraph pipeline directly in-process — no Docker,
no Neo4j server, no separate FastAPI hop, and uploaded PDFs are parsed
strictly in memory via BytesIO so raw papers are never stored in `data/`.
"""

import ntpath
import os
import re
import sys
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

try:
    import spaces
except ImportError:  # Local runs without Hugging Face ZeroGPU package
    spaces = None

# Ensure `src/` is importable on Hugging Face Spaces without editable install.
_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

load_dotenv()

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def _gpu_decorator(fn):
    """Register a ZeroGPU function on HF Spaces; no-op locally."""
    return spaces.GPU(fn) if spaces is not None else fn


def _sanitize_filename(filename: str) -> str:
    basename = ntpath.basename(filename or "")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", basename)
    return safe or "paper.pdf"


def _load_backend():
    """Import backend lazily so a missing GROQ_API_KEY shows a clear UI message."""
    from researchmind.graph import run_query
    from researchmind.ingestion import ingest_pdf_bytes
    from researchmind.vectorstore import delete_source, list_source_files, store_chunks

    return run_query, ingest_pdf_bytes, store_chunks, list_source_files, delete_source


def _format_paper_list(papers: list[str]) -> str:
    if not papers:
        return "_No papers ingested yet. Upload a PDF above to get started._"
    return "\n".join(f"- `{p}`" for p in papers)


def refresh_papers():
    try:
        _, _, _, list_source_files, _ = _load_backend()
        papers = list_source_files()
        return (
            _format_paper_list(papers),
            gr.update(choices=papers, value=None),
            gr.update(choices=papers, value=[]),
        )
    except Exception as exc:
        return (
            f"⚠️ {exc}",
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=[]),
        )


@_gpu_decorator
def ingest_uploaded_pdf(file_obj):
    if file_obj is None:
        return "⚠️ Please choose a PDF file first.", *refresh_papers()

    try:
        _, ingest_pdf_bytes, store_chunks, list_source_files, _ = _load_backend()
        file_path = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
        safe_name = _sanitize_filename(file_path.name)

        if not safe_name.lower().endswith(".pdf"):
            return "⚠️ Only `.pdf` files are accepted.", *refresh_papers()

        pdf_bytes = file_path.read_bytes()
        if not pdf_bytes:
            return "⚠️ Uploaded file is empty.", *refresh_papers()
        if len(pdf_bytes) > MAX_UPLOAD_BYTES:
            return (
                f"⚠️ File too large ({len(pdf_bytes) / 1_048_576:.1f} MB). "
                f"Maximum allowed size is {MAX_UPLOAD_BYTES // 1_048_576} MB.",
                *refresh_papers(),
            )

        chunks = ingest_pdf_bytes(pdf_bytes, source_file=safe_name)
        store_chunks(chunks)

        papers = list_source_files()
        return (
            f"✅ Ingested **{safe_name}** ({len(chunks)} page-tagged chunks created).",
            _format_paper_list(papers),
            gr.update(choices=papers, value=None),
            gr.update(choices=papers, value=[]),
        )
    except Exception as exc:
        return f"❌ Ingestion failed: {exc}", *refresh_papers()


def delete_selected_paper(paper_name: str | None):
    if not paper_name:
        return "⚠️ Select a paper to delete first.", *refresh_papers()

    try:
        _, _, _, list_source_files, delete_source = _load_backend()
        deleted = delete_source(paper_name)
        papers = list_source_files()
        return (
            f"🗑️ Deleted **{paper_name}** ({deleted} chunks removed).",
            _format_paper_list(papers),
            gr.update(choices=papers, value=None),
            gr.update(choices=papers, value=[]),
        )
    except Exception as exc:
        return f"⚠️ Could not delete `{paper_name}`: {exc}", *refresh_papers()


def chat_respond(user_message: str, history: list[dict]):
    history = history or []
    user_message = (user_message or "").strip()
    if not user_message:
        return "", history

    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
    ]

    try:
        run_query, _, _, _, _ = _load_backend()
        result = run_query(user_message, conversation_history=history_payload)
        decision = result["planner"]["decision"]
        answer = result["final_answer"]
        footer = f"\n\n---\n*Intent:* `{decision.intent}` | *Sources:* {decision.source_files}"
        assistant_msg = f"{answer}{footer}"
    except Exception as exc:
        assistant_msg = f"⚠️ {exc}"

    updated = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": assistant_msg},
    ]
    return "", updated


def compare_selected_papers(selected: list[str], aspect: str, history: list[dict]):
    history = history or []
    if not selected or len(selected) < 2:
        return "⚠️ Select at least **2 papers** to compare.", history

    aspect = (aspect or "methodologies").strip()
    papers_list = (
        ", ".join(selected[:-1]) + f", and {selected[-1]}"
        if len(selected) > 2
        else " and ".join(selected)
    )
    comparison_query = f"Compare the {aspect} of {papers_list}"

    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
    ]

    try:
        run_query, _, _, _, _ = _load_backend()
        result = run_query(comparison_query, conversation_history=history_payload)
        decision = result["planner"]["decision"]
        answer = result["final_answer"]

        warning = ""
        if len(decision.source_files) != len(selected):
            warning = (
                f"\n\n> ⚠️ You selected {len(selected)} papers, but the response only used "
                f"{len(decision.source_files)}."
            )

        output = (
            f"{answer}{warning}\n\n---\n"
            f"*Intent:* `{decision.intent}` | *Sources:* {decision.source_files}"
        )
        updated_history = history + [
            {"role": "user", "content": comparison_query},
            {"role": "assistant", "content": output},
        ]
        return output, updated_history
    except Exception as exc:
        return f"⚠️ {exc}", history


with gr.Blocks(title="ResearchMind") as demo:
    gr.Markdown(
        "# 📚 ResearchMind\n"
        "Grounded multi-agent research paper analysis — "
        "**Groq · True Hybrid BM25 + Dense RRF · ChromaDB · LangGraph**"
    )

    if not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY", "").startswith("your_"):
        gr.Markdown(
            "> ⚠️ **`GROQ_API_KEY` is not set.** Add it in your `.env` file (local) or "
            "in **Space Settings → Variables and secrets** (Hugging Face Spaces)."
        )

    with gr.Tabs():
        with gr.Tab("📄 Papers"):
            gr.Markdown(
                "Upload a research PDF. Files are parsed **directly in memory** via "
                "`io.BytesIO` — raw PDFs are never saved to local disk."
            )
            pdf_input = gr.File(label="Choose a PDF", file_types=[".pdf"], type="filepath")
            ingest_btn = gr.Button("Ingest paper", variant="primary")
            ingest_status = gr.Markdown("")

            gr.Markdown("### Papers in the store")
            papers_md = gr.Markdown("_Click Refresh to load papers._")
            refresh_btn = gr.Button("🔄 Refresh list")

            with gr.Row():
                delete_dropdown = gr.Dropdown(label="Select a paper to delete", choices=[])
                delete_btn = gr.Button("🗑️ Delete selected", variant="stop")
            delete_status = gr.Markdown("")

        with gr.Tab("💬 Ask a Question"):
            gr.Markdown(
                "Automatically routes across **Q&A**, **metadata extraction**, "
                "**comparison**, **trend/gap analysis**, **literature survey**, "
                "and **entity queries** (shared authors, metrics, corpus summary)."
            )
            import inspect

            _chatbot_kwargs = {"height": 420, "label": "ResearchMind Chat"}
            if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
                _chatbot_kwargs["type"] = "messages"
            chatbot = gr.Chatbot(**_chatbot_kwargs)
            with gr.Row():
                question_box = gr.Textbox(
                    placeholder="Ask anything about your ingested papers...",
                    show_label=False,
                    scale=5,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)
            clear_btn = gr.Button("🗑️ Clear conversation")

        with gr.Tab("🔍 Compare Papers"):
            gr.Markdown("Select **2 or more** ingested papers to compare side by side.")
            compare_select = gr.CheckboxGroup(label="Papers to compare", choices=[])
            compare_aspect = gr.Textbox(label="Aspect to compare", value="methodologies")
            compare_btn = gr.Button("Compare", variant="primary")
            compare_output = gr.Markdown("")

    demo.load(fn=refresh_papers, outputs=[papers_md, delete_dropdown, compare_select])
    refresh_btn.click(fn=refresh_papers, outputs=[papers_md, delete_dropdown, compare_select])
    ingest_btn.click(
        fn=ingest_uploaded_pdf,
        inputs=[pdf_input],
        outputs=[ingest_status, papers_md, delete_dropdown, compare_select],
    )
    delete_btn.click(
        fn=delete_selected_paper,
        inputs=[delete_dropdown],
        outputs=[delete_status, papers_md, delete_dropdown, compare_select],
    )

    send_btn.click(
        fn=chat_respond,
        inputs=[question_box, chatbot],
        outputs=[question_box, chatbot],
    )
    question_box.submit(
        fn=chat_respond,
        inputs=[question_box, chatbot],
        outputs=[question_box, chatbot],
    )
    clear_btn.click(fn=lambda: [], outputs=[chatbot])

    compare_btn.click(
        fn=compare_selected_papers,
        inputs=[compare_select, compare_aspect, chatbot],
        outputs=[compare_output, chatbot],
    )


if __name__ == "__main__":
    demo.launch(ssr_mode=False)
