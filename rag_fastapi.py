"""
Local-Hybrid-RAG FastAPI application.

This module exposes the Local-Hybrid-RAG system as a REST API built with
FastAPI. It provides endpoints for listing available LLM models, streaming
and non-streaming query responses, serving the single-page UI, and managing
documents (upload, stats, reindex, delete, reload).

Environment variables (loaded from ``.env``):
    BASE_URL   Base URL of the OpenAI-compatible LLM endpoint
               (default: http://localhost:11434/v1)
    API_KEY    API key for the LLM endpoint (default: ollama)
    MODEL      Default model name (default: llama3.1:latest)
"""

# Standard library imports
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

# Third-party imports
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

# Local application imports
from logging_setup import get_logger
from rag.rag_service import RAGService

# Project root is used to locate the ``.env`` file and other assets.
PROJECT_ROOT = Path(__file__).resolve().parent
# Load environment variables from ``.env`` without overriding existing ones.
load_dotenv(PROJECT_ROOT / ".env", override=False)


# Module-level lock that serialises LLM generation so concurrent requests
# do not interfere with each other's model configuration.
_gen_lock = threading.Lock()

# Base directory of this file, used to serve the single-page UI.
BASE_DIR = Path(__file__).parent

# Create the FastAPI application and allow cross-origin requests from any
# origin (suitable for local development; tighten for production).
app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# Application logger and the RAG service instance. ``ensure_loaded()``
# initialises the vector store / BM25 index on startup.
logger = get_logger(__name__)
rag = RAGService()
rag.ensure_loaded()

# OpenAI-compatible client configuration, read from environment variables
# with sensible local defaults.
BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("API_KEY", "ollama")
MODEL = os.getenv("MODEL", "llama3.1:latest")

# Shared OpenAI client used for model listing and (indirectly) generation.
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


class QueryBody(BaseModel):
    """Request body for query endpoints."""

    question: str
    model: str | None = None


def _sse(event: str, data: dict) -> str:
    """Format a Server-Sent Event (SSE) message.

    Args:
        event: The SSE event type (e.g. ``"stage"``, ``"result"``, ``"error"``).
        data: The payload to serialise as JSON in the ``data`` field.

    Returns:
        A string formatted as ``event: <event>\\ndata: <json>\\n\\n``.
    """
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _ollama_tags_fallback() -> list[str]:
    """Fetch available model names directly from Ollama's ``/api/tags`` endpoint.

    Used as a fallback when the OpenAI-compatible client cannot list models.

    Returns:
        A list of model name strings reported by Ollama.
    """
    p = urlparse(BASE_URL)
    root = f"{p.scheme}://{p.netloc}"
    with urllib.request.urlopen(root + "/api/tags", timeout=3) as r:
        data = json.load(r)
    return [m.get("name", "") for m in data.get("models", []) if m.get("name")]


@app.get("/api/models")
def list_models():
    """Return the list of available chat (non-embedding) models.

    First tries the OpenAI-compatible client, then falls back to Ollama's
    ``/api/tags`` endpoint. Embedding models are filtered out so only models
    suitable for generation are returned.

    Returns:
        A dict with a ``models`` list. On total failure, includes an
        ``error`` message describing what went wrong.
    """

    def is_embedding_model(name: str) -> bool:
        """Return True if ``name`` looks like an embedding model."""
        return any(k in name.lower() for k in ["embed", "nomic", "mxbai", "minilm"])

    try:
        res = client.models.list()
        names = sorted(
            {
                m.id
                for m in res.data
                if getattr(m, "id", None) and not is_embedding_model(m.id)
            }
        )
        if names:
            return {"models": names}
    except Exception as exc:
        logger.warning("OpenAI model listing failed; falling back to Ollama: %s", exc)
    try:
        names = sorted(
            {name for name in _ollama_tags_fallback() if not is_embedding_model(name)}
        )
        return (
            {"models": names} if names else {"models": [], "error": "No models pulled"}
        )
    except Exception as e:
        return {"models": [], "error": f"Ollama unreachable: {e}"}


@app.post("/query/stream")
def query_stream(body: QueryBody):
    """Stream a RAG query response as Server-Sent Events.

    The response streams progress events for each pipeline stage
    (retrieval, rerank, context, generation) followed by a final ``result``
    event containing the answer, sources, context, and a timing trace.

    Args:
        body: The query request containing the question and optional model.

    Returns:
        A ``StreamingResponse`` with media type ``text/event-stream``.
    """
    q = body.question
    # Use the requested model, falling back to the default MODEL if blank.
    effective_model = (body.model or "").strip() or MODEL

    def gen():
        t0 = time.perf_counter()

        # ============ 1. Hybrid retrieval (parent) ============
        yield _sse("stage", {"stage": "retrieval", "status": "started"})
        t_rt = time.perf_counter()

        yield _sse("stage", {"stage": "vector_search", "status": "started"})
        t_v0 = time.perf_counter()
        vr = rag.retriever._vector_search(q)
        t_vec = time.perf_counter() - t_v0
        yield _sse(
            "stage",
            {
                "stage": "vector_search",
                "status": "done",
                "time": t_vec,
                "details": {"hits": len(vr)},
            },
        )

        yield _sse("stage", {"stage": "bm25_search", "status": "started"})
        t_b0 = time.perf_counter()
        br = rag.retriever._bm25_search(q)
        t_bm25 = time.perf_counter() - t_b0
        yield _sse(
            "stage",
            {
                "stage": "bm25_search",
                "status": "done",
                "time": t_bm25,
                "details": {"hits": len(br)},
            },
        )

        yield _sse("stage", {"stage": "merged", "status": "started"})  # ← was "merge"
        t_m0 = time.perf_counter()
        merged = rag.retriever._merge_results(vr, br)
        t_merge = time.perf_counter() - t_m0
        yield _sse(
            "stage",
            {
                "stage": "merged",
                "status": "done",
                "time": t_merge,
                "details": {"count": len(merged)},
            },
        )

        t_ret = time.perf_counter() - t_rt
        yield _sse(
            "stage",
            {
                "stage": "retrieval",
                "status": "done",
                "time": t_ret,
                "details": {"vector": len(vr), "bm25": len(br), "merged": len(merged)},
            },
        )

        # ============ 2. Rerank ============
        yield _sse("stage", {"stage": "rerank", "status": "started"})
        t_r0 = time.perf_counter()
        rer = rag.reranker.rerank(q, merged)
        t_rr = time.perf_counter() - t_r0
        top = max((r.rerank_score for r in rer), default=0.0)
        yield _sse(
            "stage",
            {
                "stage": "rerank",
                "status": "done",
                "time": t_rr,
                "details": {"candidates": len(rer), "top_score": top},
            },
        )

        # ============ 3. Context ============
        yield _sse("stage", {"stage": "context", "status": "started"})
        t_c0 = time.perf_counter()
        filt = rag.context_builder.filter_results(rer)
        ctx = rag.context_builder.build(rer)
        t_ctx = time.perf_counter() - t_c0
        yield _sse(
            "stage",
            {
                "stage": "context",
                "status": "done",
                "time": t_ctx,
                "details": {"used": len(filt)},
            },
        )

        # ============ 4. Generation ============
        yield _sse("stage", {"stage": "llm", "status": "started"})
        t_l0 = time.perf_counter()
        try:
            with _gen_lock:
                rag.configure_model(effective_model)
                # resp = rag.query(q)
                resp = rag.generate_answer(question=q, context=ctx , reranked_results=rer)
        except Exception as exc:
            yield _sse("stage", {"stage": "llm", "status": "error", "error": str(exc)})
            yield _sse("error", {"message": str(exc)})
            return
        t_llm = time.perf_counter() - t_l0
        yield _sse(
            "stage",
            {
                "stage": "llm",
                "status": "done",
                "time": t_llm,
                "details": {"chars": len(resp.answer or "")},
            },
        )

        # ============ Final payload ============
        total = time.perf_counter() - t0
        sources = [
            {
                "metadata": s.metadata,
                "chunk_id": s.chunk_id,
                "hybrid_score": getattr(s, "hybrid_score", 0),
                "rerank_score": getattr(s, "rerank_score", 0),
                "text": getattr(s, "text", ""),
            }
            for s in (resp.sources or [])
        ]
        debug = [
            {
                "metadata": r.metadata,
                "text": r.text,
                "hybrid_score": getattr(r, "hybrid_score", 0),
                "rerank_score": getattr(r, "rerank_score", 0),
            }
            for r in rer
        ]

        yield _sse(
            "result",
            {
                "answer": resp.answer,
                "sources": sources,
                "context": ctx,
                "debug": debug,
                "model": effective_model,
                "trace": {
                    "vector": len(vr),
                    "bm25": len(br),
                    "merged": len(merged),
                    "reranked": len(rer),
                    "used": len(filt),
                    "top_score": top,
                    "t_vector": t_vec,
                    "t_bm25": t_bm25,
                    "t_merge": t_merge,
                    "t_retrieval": t_ret,
                    "t_rerank": t_rr,
                    "t_context": t_ctx,
                    "t_llm": t_llm,
                    "total": total,
                    "model": effective_model,  # ← fixes "Model: default"
                },
            },
        )

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Serve the single-page UI at "/"
@app.get("/", include_in_schema=False)
def index():
    """Serve the main single-page UI (index.html), excluded from OpenAPI schema."""
    return FileResponse(BASE_DIR / "index.html")


# Serve the single-page UI at "/rag"
@app.get("/rag", include_in_schema=False)
def index():
    """Serve the legacy single-page UI (index-old.html), excluded from OpenAPI schema."""
    return FileResponse(BASE_DIR / "index-old.html")

@app.get("/status")
def status():
    """Return RAG service readiness and index statistics."""
    s = rag.status()
    return {
        "ready": s["ready"],
        "collection": s["collection"],
        "chunk_count": s["chunk_count"],
    }


@app.get("/documents/stats")
def doc_stats():
    """Return per-document statistics from the RAG service."""
    return rag.document_stats()


@app.get("/documents")
def documents():
    """Return the list of indexed documents."""
    return rag.list_documents()


@app.post("/documents/upload")
async def upload(file: UploadFile = File(...)):
    """Upload a document to the ``knowledge`` folder and index it.

    The uploaded file is saved to ``knowledge/<filename>`` (creating the
    folder if needed) and then passed to the RAG service for indexing.

    Args:
        file: The uploaded file.

    Returns:
        A dict with ``skipped`` (whether indexing was skipped) and ``message``.
    """
    p = Path("knowledge") / (file.filename or "upload")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(await file.read())
    res = rag.add_document(str(p))
    return {"skipped": int(bool(res.get("skipped", 0))), "message": "ok"}


@app.post("/documents/{name}/reindex")
def reindex(name: str):
    """Reindex the document with the given name."""
    rag.reindex_document(name)
    return {"message": "reindexed"}


@app.delete("/documents/{name}")
def delete(name: str, delete_file: bool = True):
    """Delete the document with the given name.

    Args:
        name: The document name to remove.
        delete_file: Whether to also delete the underlying file (default True).

    Returns:
        A dict with ``message``.
    """
    rag.remove_document(file_name=name, delete_file=delete_file)
    return {"message": "deleted"}


@app.post("/reload")
def reload_kb():
    """Reload the knowledge base (re-initialise the RAG service index)."""
    rag.reload()
    return {"message": "reloaded"}


@app.post("/query")
def query(body: QueryBody):
    """Run a non-streaming RAG query and return the full result.

    Executes the full pipeline (vector search, BM25 search, merge, rerank,
    context building, generation) and returns the answer, sources, context,
    debug info, and a timing trace in a single JSON response.

    Args:
        body: The query request containing the question and optional model.

    Returns:
        A dict with ``answer``, ``sources``, ``context``, ``trace``, and
        ``debug`` keys.
    """
    import time

    q = body.question
    # Use the requested model, falling back to the default MODEL if blank.
    effective_model = (body.model or "").strip() or MODEL
    t0 = time.perf_counter()

    # Stage 1: vector search
    t = time.perf_counter()
    vr = rag.retriever._vector_search(q)
    t_vec = time.perf_counter() - t
    # Stage 2: BM25 search
    t = time.perf_counter()
    br = rag.retriever._bm25_search(q)
    t_bm = time.perf_counter() - t
    # Stage 3: merged retrieval
    t = time.perf_counter()
    merged = rag.retriever.retrieve(q)
    t_ret = time.perf_counter() - t
    # Stage 4: rerank
    t = time.perf_counter()
    rer = rag.reranker.rerank(q, merged)
    t_rr = time.perf_counter() - t
    # Stage 5: filter + build context
    t = time.perf_counter()
    filt = rag.context_builder.filter_results(rer)
    ctx = rag.context_builder.build(rer)
    t_ctx = time.perf_counter() - t
    # Stage 6: generation (serialised with the module-level lock)
    t = time.perf_counter()
    with _gen_lock:
        rag.configure_model(effective_model)
        resp = rag.query(q)
    t_llm = time.perf_counter() - t
    total = time.perf_counter() - t0

    sources = [
        {
            "metadata": s.metadata,
            "chunk_id": s.chunk_id,
            "hybrid_score": getattr(s, "hybrid_score", 0),
            "rerank_score": getattr(s, "rerank_score", 0),
        }
        for s in (resp.sources or [])
    ]

    debug = [
        {
            "metadata": r.metadata,
            "text": r.text,
            "hybrid_score": getattr(r, "hybrid_score", 0),
            "rerank_score": getattr(r, "rerank_score", 0),
        }
        for r in rer
    ]

    return {
        "answer": resp.answer,
        "sources": sources,
        "context": ctx,
        "trace": {
            "vector": len(vr),
            "bm25": len(br),
            "merged": len(merged),
            "reranked": len(rer),
            "used": len(filt),
            "top_score": max((r.rerank_score for r in rer), default=0.0),
            "t_retrieval": t_ret,
            "t_rerank": t_rr,
            "t_context": t_ctx,
            "t_llm": t_llm,
            "total": total,
        },
        "debug": debug,
    }


if __name__ == "__main__":
    # Run the API with uvicorn when this file is executed directly.
    import uvicorn

    uvicorn.run("rag_fastapi:app", host="127.0.0.1", port=8000, reload=True)
