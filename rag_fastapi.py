import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

from logging_setup import get_logger
from rag.rag_service import RAGService

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


_gen_lock = threading.Lock()

BASE_DIR = Path(__file__).parent

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)
logger = get_logger(__name__)
rag = RAGService()
rag.ensure_loaded()

BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("API_KEY", "ollama")
MODEL = os.getenv("MODEL", "llama3.1:latest")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


class QueryBody(BaseModel):
    question: str
    model: str | None = None


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _ollama_tags_fallback() -> list[str]:
    p = urlparse(BASE_URL)
    root = f"{p.scheme}://{p.netloc}"
    with urllib.request.urlopen(root + "/api/tags", timeout=3) as r:
        data = json.load(r)
    return [m.get("name", "") for m in data.get("models", []) if m.get("name")]


@app.get("/api/models")
def list_models():
    def is_embedding_model(name: str) -> bool:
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
    q = body.question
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
    return FileResponse(BASE_DIR / "index.html")


# Serve the single-page UI at "/"
@app.get("/rag", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "index-old.html")

@app.get("/status")
def status():
    s = rag.status()
    return {
        "ready": s["ready"],
        "collection": s["collection"],
        "chunk_count": s["chunk_count"],
    }


@app.get("/documents/stats")
def doc_stats():
    return rag.document_stats()


@app.get("/documents")
def documents():
    return rag.list_documents()


@app.post("/documents/upload")
async def upload(file: UploadFile = File(...)):
    p = Path("knowledge") / (file.filename or "upload")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(await file.read())
    res = rag.add_document(str(p))
    return {"skipped": int(bool(res.get("skipped", 0))), "message": "ok"}


@app.post("/documents/{name}/reindex")
def reindex(name: str):
    rag.reindex_document(name)
    return {"message": "reindexed"}


@app.delete("/documents/{name}")
def delete(name: str, delete_file: bool = True):
    rag.remove_document(file_name=name, delete_file=delete_file)
    return {"message": "deleted"}


@app.post("/reload")
def reload_kb():
    rag.reload()
    return {"message": "reloaded"}


@app.post("/query")
def query(body: QueryBody):
    import time

    q = body.question
    effective_model = (body.model or "").strip() or MODEL
    t0 = time.perf_counter()

    t = time.perf_counter()
    vr = rag.retriever._vector_search(q)
    t_vec = time.perf_counter() - t
    t = time.perf_counter()
    br = rag.retriever._bm25_search(q)
    t_bm = time.perf_counter() - t
    t = time.perf_counter()
    merged = rag.retriever.retrieve(q)
    t_ret = time.perf_counter() - t
    t = time.perf_counter()
    rer = rag.reranker.rerank(q, merged)
    t_rr = time.perf_counter() - t
    t = time.perf_counter()
    filt = rag.context_builder.filter_results(rer)
    ctx = rag.context_builder.build(rer)
    t_ctx = time.perf_counter() - t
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
    import uvicorn

    uvicorn.run("rag_fastapi:app", host="127.0.0.1", port=8000, reload=True)
