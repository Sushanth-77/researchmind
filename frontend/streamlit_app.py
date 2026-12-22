"""
ResearchMind Streamlit frontend (self-contained, Hugging Face Spaces ready).

Calls the ResearchMind Python orchestration pipeline directly in-process —
no separate FastAPI server, no Docker container, and uploaded PDFs are parsed
strictly in memory via BytesIO so they are never saved to local disk.
"""

import ntpath
import re

import streamlit as st

st.set_page_config(page_title="ResearchMind", page_icon="📚", layout="wide")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_delete" not in st.session_state:
    st.session_state.pending_delete = None

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def _sanitize_filename(filename: str) -> str:
    basename = ntpath.basename(filename or "")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", basename)
    return safe or "paper.pdf"


st.title("📚 ResearchMind")
st.caption(
    "Grounded multi-agent research paper analysis — "
    "Groq · Hybrid BM25 + Dense RRF · ChromaDB · LangGraph"
)

try:
    from researchmind.graph import run_query
    from researchmind.ingestion import ingest_pdf_bytes
    from researchmind.vectorstore import delete_source, list_source_files, store_chunks
except EnvironmentError as exc:
    st.error(
        f"⚠️ Configuration error: {exc}\n\n"
        "Set `GROQ_API_KEY` in your `.env` file (local) or in "
        "**Space Settings → Secrets** (Hugging Face Spaces)."
    )
    st.stop()

tab_papers, tab_chat, tab_compare = st.tabs(
    ["📄 Papers", "💬 Ask a Question", "🔍 Compare Papers"]
)

with tab_papers:
    st.subheader("Upload a paper")
    st.caption("PDFs are parsed directly in memory — raw files are never saved to disk.")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file is not None and st.button("Ingest this paper"):
        pdf_bytes = uploaded_file.getvalue()
        safe_name = _sanitize_filename(uploaded_file.name)

        if len(pdf_bytes) > MAX_UPLOAD_BYTES:
            st.error(
                f"❌ File too large ({len(pdf_bytes) / 1_048_576:.1f} MB). "
                f"Max allowed is {MAX_UPLOAD_BYTES // 1_048_576} MB."
            )
        else:
            with st.spinner(f"Parsing & embedding {safe_name}..."):
                try:
                    chunks = ingest_pdf_bytes(pdf_bytes, source_file=safe_name)
                    store_chunks(chunks)
                    st.success(
                        f"✅ Ingested **{safe_name}** ({len(chunks)} page-tagged chunks created)."
                    )
                except Exception as exc:
                    st.error(f"❌ Ingestion failed: {exc}")

    st.divider()
    st.subheader("Papers in the store")

    if st.button("🔄 Refresh list"):
        st.rerun()

    try:
        papers = list_source_files()
        if papers:
            for paper in papers:
                col_name, col_btn = st.columns([6, 1])
                col_name.write(f"- {paper}")

                if st.session_state.pending_delete == paper:
                    if col_btn.button("✅ Confirm", key=f"confirm_{paper}", type="primary"):
                        try:
                            deleted = delete_source(paper)
                            st.success(f"🗑️ Deleted '{paper}' ({deleted} chunks removed).")
                            st.session_state.pending_delete = None
                            st.rerun()
                        except Exception as exc:
                            st.error(f"⚠️ Could not delete '{paper}': {exc}")
                            st.session_state.pending_delete = None
                else:
                    if col_btn.button("🗑️", key=f"delete_{paper}", help=f"Delete {paper}"):
                        st.session_state.pending_delete = paper
                        st.rerun()
        else:
            st.info("No papers ingested yet. Upload one above to get started.")
    except Exception as exc:
        st.error(f"⚠️ Error listing papers: {exc}")

with tab_chat:
    st.subheader("Ask anything about your ingested papers")
    st.caption(
        "Automatically routes across Q&A, metadata extraction, comparison, "
        "trend/gap analysis, literature survey, and entity queries."
    )

    if st.button("🗑️ Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("intent"):
                st.caption(
                    f"Intent: `{message['intent']}` | Sources: {message.get('source_files', [])}"
                )

    user_query = st.chat_input("Ask a question...")

    if user_query:
        history_payload = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_history
        ]

        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = run_query(user_query, conversation_history=history_payload)
                    decision = result["planner"]["decision"]
                    answer = result["final_answer"]

                    st.markdown(answer)
                    st.caption(
                        f"Intent: `{decision.intent}` | Sources: {decision.source_files}"
                    )
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "intent": decision.intent,
                        "source_files": decision.source_files,
                    })
                except Exception as exc:
                    st.error(f"⚠️ {exc}")
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": f"⚠️ Error: {exc}"}
                    )

with tab_compare:
    st.subheader("Compare papers")
    st.caption(
        "Select two or more papers to compare side by side. Explicitly naming them "
        "removes ambiguity in which papers should be included."
    )

    try:
        available_papers = list_source_files()
    except Exception as exc:
        st.error(f"⚠️ Error loading papers: {exc}")
        available_papers = []

    if len(available_papers) < 2:
        st.info("Ingest at least 2 papers (in the Papers tab) to use comparison.")
    else:
        selected = st.multiselect(
            f"Select 2 to {len(available_papers)} papers to compare",
            options=available_papers,
            max_selections=len(available_papers),
        )
        aspect = st.text_input("What aspect should be compared?", value="methodologies")

        if st.button("Compare", disabled=len(selected) < 2):
            papers_list = (
                ", ".join(selected[:-1]) + f", and {selected[-1]}"
                if len(selected) > 2
                else " and ".join(selected)
            )
            comparison_query = f"Compare the {aspect} of {papers_list}"

            history_payload = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.chat_history
            ]

            with st.spinner(f"Comparing {len(selected)} papers..."):
                try:
                    result = run_query(comparison_query, history_payload)
                    decision = result["planner"]["decision"]
                    answer = result["final_answer"]

                    st.markdown(answer)
                    st.caption(
                        f"Intent: `{decision.intent}` | Sources: {decision.source_files}"
                    )

                    st.session_state.chat_history.append(
                        {"role": "user", "content": comparison_query}
                    )
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "intent": decision.intent,
                        "source_files": decision.source_files,
                    })

                    if len(decision.source_files) != len(selected):
                        st.warning(
                            f"⚠️ You selected {len(selected)} papers, but the response only used "
                            f"{len(decision.source_files)}. Try naming fewer papers per comparison "
                            f"if this happens often."
                        )
                except Exception as exc:
                    st.error(f"⚠️ {exc}")
