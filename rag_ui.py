"""
RAG Workbench — Pro Edition

Interactive RAG Testing Console with:
- Live pipeline tracing & per-step timing
- Chat history & question reuse
- Tabs for Ask / History
- Example question chips
- Downloadable answer, sources, context
- Feedback capture

The UI deliberately separates retrieval, reranking, context construction, and
generation so each pipeline stage can be observed and diagnosed independently.
"""

import time
from pathlib import Path

import pandas as pd
import streamlit as st

from rag.rag_service import RAGService

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="RAG Workbench",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================
# CUSTOM STYLES
# ==========================================================

st.markdown(
    """
<style>
    .main > div { padding-top: 1rem; }

    /* Hero header */
    .hero {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(102,126,234,.25);
    }
    .hero h1 { margin: 0; font-size: 2rem; font-weight: 800; }
    .hero p  { margin: .25rem 0 0; opacity: .9; }

    /* Retrieval funnel */
    .funnel { display:flex; gap:12px; align-items:center; justify-content:space-between; }
    .funnel .stage {
        flex:1; text-align:center; padding:14px; border-radius:12px;
        background: linear-gradient(135deg,#eef2ff,#f8fafc);
        border:1px solid #e5e7eb;
    }
    .funnel .stage .num { font-size:1.4rem; font-weight:800; color:#4338ca; }
    .funnel .stage .lbl {
        font-size:.72rem; color:#6b7280;
        text-transform:uppercase; letter-spacing:.05em;
    }

    /* Chat bubbles */
    .chat-q {
        background:#eef2ff; padding:.7rem 1rem;
        border-radius:12px; margin-bottom:.5rem;
    }
    .chat-a {
        background:#f9fafb; padding:.7rem 1rem;
        border-radius:12px; margin-bottom:1rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ==========================================================
# CACHE RAG
# ==========================================================


@st.cache_resource(show_spinner="Booting RAG service…")
def get_rag():
    """Create and initialize one shared RAG service for the Streamlit session."""
    rag = RAGService()
    rag.ensure_loaded()
    return rag


# Streamlit reruns this script on each interaction, so keep the service cached
# while storing only user-facing state in st.session_state.
rag = get_rag()


# ==========================================================
# SESSION STATE
# ==========================================================

if "processed_uploads" not in st.session_state:
    # Reserved for tracking uploads that have already been processed.
    st.session_state.processed_uploads = set()

if "history" not in st.session_state:
    st.session_state.history = []  # Ordered list of question/answer records.

if "question_input" not in st.session_state:
    st.session_state.question_input = ""

# ==========================================================
# HELPERS
# ==========================================================

EXAMPLE_QUESTIONS = [
    "Why should a magnesium ribbon be cleaned before burning in air?",
    "Difference between displacement and double displacement reactions?",
    "Explain photosynthesis in short.",
    "Define oxidation and reduction with examples.",
]


def funnel_stage(num: int, label: str) -> str:
    """Render one numbered stage for the retrieval funnel."""
    return (
        f'<div class="stage">'
        f'<div class="num">{num}</div>'
        f'<div class="lbl">{label}</div>'
        f"</div>"
    )


# ==========================================================
# HEADER
# ==========================================================

st.markdown(
    """
    <div class="hero">
        <h1 align="center">📚 RAG Workbench</h1>
        <p align="center">Hybrid Retrieval · BM25 · FlashRank · ChromaDB · Ollama</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:
    # Refresh status and registry metadata on every rerun so UI counts stay
    # synchronized after reindex, delete, upload, or reload actions.
    status = rag.status()
    ready = status["ready"]
    registry_stats = rag.document_stats()
    st.markdown(
        f"""
### ⚙️ Knowledge Base: {"🟢 Ready" if ready else "🟡 Loading"}
""",
        unsafe_allow_html=True,
    )
    st.markdown(f"### ⚙️Collection: {status['collection']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Docs", registry_stats["document_count"])

    c2.metric("Chunks", status["chunk_count"])

    c3.metric("Registry", registry_stats["total_chunks"])
    # ==========================================================
    # DOCUMENT MANAGEMENT
    # ==========================================================

    st.subheader("📂 Indexed Documents")

    documents = rag.list_documents()

    if not documents:
        st.info("No indexed documents found.")

    else:
        document_df = pd.DataFrame(
            [
                {
                    "File": doc.get("file_name", "unknown"),
                    "Chunks": doc.get(
                        "chunk_count",
                        0,
                    ),
                    "Indexed": doc.get(
                        "indexed_at",
                        "",
                    )[:19],
                }
                for doc in documents
            ]
        )

        st.dataframe(
            document_df,
            width="stretch",
            hide_index=True,
        )

        st.markdown("### Document Actions")

        selected_file = st.selectbox(
            "Select Document",
            options=[doc["file_name"] for doc in documents],
        )

        col1, col2 = st.columns(2)

        with col1:
            if st.button("♻️ Reindex", width="stretch") and selected_file is not None:
                # Rebuild this document's chunks without removing the source file.
                with st.spinner("Reindexing..."):
                    result = rag.reindex_document(selected_file)
                st.success(f"Reindexed: {selected_file}")

        with col2:
            if st.button("🗑 Delete", width="stretch") and selected_file is not None:
                # Remove both the index entry and the persisted source PDF.
                result = rag.remove_document(file_name=selected_file, delete_file=True)
                st.success(f"Deleted: {selected_file}")
                time.sleep(1)
                st.rerun()

    st.divider()
    st.markdown("### 📤 Ingest")
    uploaded_pdf = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded_pdf and st.button("Index Document", width="stretch"):
        # Save uploaded bytes before indexing so the RAG service can process
        # the document through the same path as repository-local PDFs.
        save_path = Path("knowledge") / uploaded_pdf.name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as fp:
            fp.write(uploaded_pdf.getbuffer())
        with st.spinner("Indexing document..."):
            result = rag.add_document(str(save_path))
        if result.get("skipped", 0):
            st.warning("Document already indexed.")
            st.toast("Document already exists.", icon="ℹ️")
        else:
            st.success(f"Indexed {uploaded_pdf.name}")
            st.toast("Document successfully indexed.", icon="✅")

        time.sleep(1)
        st.rerun()

    if st.button("🔄 Reload Knowledge Base", width="stretch"):
        with st.spinner("Reloading Knowledge Base…"):
            rag.reload()
        st.toast("Knowledge Base reloaded ✅", icon="✅")

    st.divider()
    st.markdown("### 🧪 Display Options")
    # These switches only control output visibility; they do not alter the query pipeline.
    show_debug = st.toggle("Show retrieval debug", value=True)
    show_context = st.toggle("Show final context", value=True)
    show_trace = st.toggle("Show execution trace", value=True)

    st.divider()
    if st.button("🧹 Clear chat history", width="stretch"):
        st.session_state.history = []
        st.toast("History cleared", icon="🧹")

# ==========================================================
# TABS
# ==========================================================

tab_ask, tab_history = st.tabs(["💬 Ask", "🗂️ History"])

# ==========================================================
# ASK TAB
# ==========================================================

with tab_ask:
    st.markdown("#### Ask a question")

    # Example chips
    st.caption("Try an example:")
    chip_cols = st.columns(len(EXAMPLE_QUESTIONS))
    for i, (col, q) in enumerate(zip(chip_cols, EXAMPLE_QUESTIONS)):
        short = q if len(q) <= 30 else q[:28] + "…"
        if col.button(short, key=f"chip_{i}", width="stretch"):
            st.session_state.question_input = q
            st.rerun()

    question = st.text_area(
        "Question",
        key="question_input",
        label_visibility="collapsed",
        height=110,
        placeholder="Type your question…",
    )

    col_ask, col_clear = st.columns([4, 1])
    ask_button = col_ask.button("🚀 Ask RAG", type="primary", width="stretch")
    if col_clear.button("Clear", width="stretch"):
        st.session_state.question_input = ""
        st.rerun()

    # ---------------------------------------------------
    # QUERY
    # ---------------------------------------------------
    if ask_button and question.strip():
        try:
            with st.status("Running RAG pipeline…", expanded=True) as pipe_status:
                # Use a monotonic clock so displayed timings are not affected by
                # system clock adjustments.
                t0 = time.perf_counter()

                # Step 1 — retrieval
                st.write("🔍 Hybrid retrieval…")
                t = time.perf_counter()
                # Expose each retrieval branch in the trace before evaluating
                # the service's merged hybrid retrieval result.
                vector_results = rag.retriever._vector_search(question)
                bm25_results = rag.retriever._bm25_search(question)
                retrieval_results = rag.retriever.retrieve(question)
                t_retrieval = time.perf_counter() - t
                st.write(
                    f"  ↳ Vector={len(vector_results)} · BM25={len(bm25_results)} "
                    f"· Merged={len(retrieval_results)}"
                )

                # Step 2 — rerank
                st.write("🎯 FlashRank re-ranking…")
                t = time.perf_counter()
                reranked_results = rag.reranker.rerank(question, retrieval_results)
                t_rerank = time.perf_counter() - t
                top_score = max((r.rerank_score for r in reranked_results), default=0.0)
                st.write(
                    f"  ↳ Candidates={len(reranked_results)} · TopScore={top_score:.4f}"
                )

                # Step 3 — context
                st.write("🧱 Building context…")
                t = time.perf_counter()
                # Filtering identifies the chunks retained for generation; build
                # converts those reranked chunks into the final prompt context.
                filtered_results = rag.context_builder.filter_results(reranked_results)
                context = rag.context_builder.build(reranked_results)
                t_context = time.perf_counter() - t
                st.write(f"  ↳ Chunks used={len(filtered_results)}")

                # Step 4 — generation
                st.write("🤖 Generating answer…")
                t = time.perf_counter()
                # query() reruns retrieval internally and produces the response
                # and source metadata displayed below.
                response = rag.query(question)
                t_llm = time.perf_counter() - t

                total = time.perf_counter() - t0
                pipe_status.update(
                    label=f"✅ Done in {total:.2f}s",
                    state="complete",
                    expanded=False,
                )

            # Persist to history
            # Preserve the answer, context, sources, and timings together so a
            # previous run can be reviewed without querying the RAG service again.
            st.session_state.history.append(
                {
                    "question": question,
                    "answer": response.answer,
                    "sources": response.sources,
                    "context": context,
                    "trace": {
                        "vector": len(vector_results),
                        "bm25": len(bm25_results),
                        "merged": len(retrieval_results),
                        "reranked": len(reranked_results),
                        "used": len(filtered_results),
                        "top_score": top_score,
                        "t_retrieval": t_retrieval,
                        "t_rerank": t_rerank,
                        "t_context": t_context,
                        "t_llm": t_llm,
                        "total": total,
                    },
                }
            )

            # ---------------------------------------------------
            # ANSWER
            # ---------------------------------------------------
            st.markdown("### 📝 Answer")
            st.success(response.answer)
            st.download_button(
                "📋 Download answer",
                data=response.answer,
                file_name="answer.md",
                mime="text/markdown",
            )

            # ---------------------------------------------------
            # FUNNEL
            # ---------------------------------------------------
            st.markdown("### 🕳️ Retrieval Funnel")
            st.markdown(
                f"""
                <div class="funnel">
                    {funnel_stage(len(vector_results), "Vector")}
                    {funnel_stage(len(bm25_results), "BM25")}
                    {funnel_stage(len(retrieval_results), "Merged")}
                    {funnel_stage(len(reranked_results), "Reranked")}
                    {funnel_stage(len(filtered_results), "Used")}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # ---------------------------------------------------
            # EXECUTION TRACE (with timings)
            # ---------------------------------------------------
            if show_trace:
                st.markdown("### ⚙️ Execution Trace")
                trace_rows = [
                    {
                        "Stage": "Hybrid Retrieval",
                        "Time (s)": round(t_retrieval, 3),
                        "Details": (
                            f"Vector={len(vector_results)} · "
                            f"BM25={len(bm25_results)} · "
                            f"Merged={len(retrieval_results)}"
                        ),
                    },
                    {
                        "Stage": "FlashRank Re-Rank",
                        "Time (s)": round(t_rerank, 3),
                        "Details": (
                            f"Candidates={len(reranked_results)} · "
                            f"TopScore={top_score:.4f}"
                        ),
                    },
                    {
                        "Stage": "Context Builder",
                        "Time (s)": round(t_context, 3),
                        "Details": f"Chunks used={len(filtered_results)}",
                    },
                    {
                        "Stage": "Answer Generation",
                        "Time (s)": round(t_llm, 3),
                        "Details": "LLM inference",
                    },
                ]
                st.dataframe(
                    pd.DataFrame(trace_rows),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(f"⏱️ **Total pipeline time:** {total:.2f}s")

            # ---------------------------------------------------
            # SOURCES
            # ---------------------------------------------------
            if response.sources:
                st.markdown("### 📚 Sources")
                rows = []
                for src in response.sources:
                    rows.append(
                        {
                            "File": src.metadata.get("source", "unknown"),
                            "Page": src.metadata.get("page", "-"),
                            "Chunk": src.chunk_id,
                            "Hybrid": round(getattr(src, "hybrid_score", 0.0), 4),
                            "Rerank": round(getattr(src, "rerank_score", 0.0), 4),
                        }
                    )
                df = pd.DataFrame(rows)
                st.dataframe(df, width="stretch", hide_index=True)
                st.download_button(
                    "⬇️ Download sources CSV",
                    df.to_csv(index=False).encode("utf-8"),
                    "sources.csv",
                    "text/csv",
                )

            # ---------------------------------------------------
            # FINAL CONTEXT
            # ---------------------------------------------------
            if show_context:
                with st.expander("📄 Final Context Sent to LLM", expanded=False):
                    st.code(context, language="markdown")
                    st.download_button(
                        "⬇️ Download context",
                        context,
                        "context.md",
                        "text/markdown",
                    )

            # ---------------------------------------------------
            # RETRIEVAL DEBUG
            # ---------------------------------------------------
            if show_debug:
                with st.expander("🔍 Retrieval Debug", expanded=False):
                    for rank, r in enumerate(reranked_results, start=1):
                        col_a, col_b, col_c = st.columns([4, 1, 1])
                        col_a.markdown(
                            f"**Rank {rank}** — page `{r.metadata.get('page')}`"
                        )
                        col_b.metric("Hybrid", f"{r.hybrid_score:.3f}")
                        col_c.metric("Rerank", f"{r.rerank_score:.3f}")
                        st.code(r.text, language="text")
                        st.divider()

            # ---------------------------------------------------
            # FEEDBACK
            # ---------------------------------------------------
            st.markdown("##### Was this answer helpful?")
            fb1, fb2, _ = st.columns([1, 1, 6])
            if fb1.button("👍 Yes", key="fb_yes"):
                st.toast("Thanks for the feedback!", icon="👍")
            if fb2.button("👎 No", key="fb_no"):
                st.toast("Feedback recorded.", icon="👎")

        except Exception as exc:
            st.error(f"❌ Pipeline failed: {exc}")

    elif ask_button:
        st.warning("Please enter a question first.")

# ==========================================================
# HISTORY TAB
# ==========================================================

with tab_history:
    st.markdown("#### Conversation History")

    if not st.session_state.history:
        st.info("No questions asked yet. Head over to the **Ask** tab to get started.")
    else:
        for i, item in enumerate(reversed(st.session_state.history), start=1):
            with st.expander(f"Q{i}: {item['question'][:80]}", expanded=False):
                st.markdown(
                    f'<div class="chat-q">🙋 {item["question"]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="chat-a">🤖 {item["answer"]}</div>',
                    unsafe_allow_html=True,
                )

                tr = item["trace"]
                st.caption(
                    f"⏱️ {tr['total']:.2f}s · "
                    f"Vector {tr['vector']} → Merged {tr['merged']} → "
                    f"Reranked {tr['reranked']} → Used {tr['used']}"
                )

                if st.button("♻️ Reuse this question", key=f"reuse_{i}"):
                    st.session_state.question_input = item["question"]
                    st.rerun()
