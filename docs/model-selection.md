# Model Selection — Embeddings & Re-Ranking

This document describes the **default models** used by the Local Hybrid RAG System and how to switch them based on your hardware and quality requirements.

---

## Defaults (out of the box)

| Role | Model | Backend | Why we chose it |
|---|---|---|---|
| **Embeddings** | `nomic-embed-text` (768-dim) | Ollama | Small (~274 MB), fast, strong English quality, runs comfortably on CPU. Great default for laptops. |
| **Re-ranking** | `ms-marco-MiniLM-L-12-v2` | FlashRank (ONNX, in-process) | ~100 MB, ~10 ms/query, no GPU required. Cross-encoder quality — far better than vector cosine alone. Ollama has no native rerank API, so FlashRank is the right local choice. |
| **Generation (LLM)** | `llama3.1:latest` | Ollama | Balanced general-purpose chat model. |

These are defined in `.env`:

```env
RAG_EMBEDDING_MODEL=nomic-embed-text
MODEL=llama3.1:latest
```

The FlashRank model is set in `rag/retrieval/reranker.py`:

```python
RANKER_MODEL = "ms-marco-MiniLM-L-12-v2"
```

---

## Switching the **embedding** model

### How

1. Pull the new model:
   ```bash
   ollama pull qwen3-embedding:0.6b
   ```
2. Update `.env`:
   ```env
   RAG_EMBEDDING_MODEL=qwen3-embedding:0.6b
   ```
3. **Rebuild the knowledge base** (required — vector dimensions and semantic space change):
   ```bash
   # from the UI: click 🔄 Reload Knowledge Base
   # or from Python:
   python -c "from rag.knowledgebase.kb_manager import KBManager; KBManager().rebuild()"
   ```

> ⚠️ **You cannot mix embeddings.** Chunks embedded with `nomic-embed-text` will not be comparable to a `qwen3-embedding` query vector. A rebuild is mandatory.

### Recommended alternatives by resource tier

| Tier | Model | Dims | Disk | Min RAM | Notes |
|---|---|---|---|---|---|
| **Minimal** (laptop) | `nomic-embed-text` *(default)* | 768 | 274 MB | 2 GB | Best size/quality balance for CPU. |
| **Minimal** (ultra-light) | `all-minilm` | 384 | 46 MB | 512 MB | Lowest footprint; weaker quality. |
| **Balanced** | `qwen3-embedding:0.6b` | 1024 | 639 MB | 4 GB | Best quality for a standard laptop. |
| **High** | `mxbai-embed-large` | 1024 | 670 MB | 4 GB | Strong English quality. |
| **Cloud / GPU** | `qwen3-embedding:4b` | 2560 | 2.5 GB | 8 GB VRAM | Excellent multilingual quality. |
| **Cloud / GPU** | `qwen3-embedding:8b` | 4096 | 4.7 GB | 16 GB VRAM | Top-tier quality; heavier. |

> Pick the smallest model that meets your quality bar — larger embeddings mean slower ingest, larger `chroma_db/`, and slower queries.

---

## Switching the **re-ranking** model

FlashRank ships several models — pick one by changing `RANKER_MODEL` in `rag/retrieval/reranker.py` and restarting the app:

```python
RANKER_MODEL = "ms-marco-MiniLM-L-12-v2"   # default
```

### Available FlashRank models

| Model | Size | Speed | Quality | Best for |
|---|---|---|---|---|
| `ms-marco-TinyBERT-L-2-v2` | ~15 MB | ⚡⚡⚡ fastest | Fair | Ultra-low-latency CPU |
| `ms-marco-MiniLM-L-4-v2` | ~30 MB | ⚡⚡ fast | Good | Balanced CPU |
| `ms-marco-MiniLM-L-12-v2` *(default)* | ~100 MB | ⚡ good | Very good | Standard choice |
| `rank-T5-flan` | ~200 MB | slower | Strong | Best quality (CPU-friendly) |
| `ms-marco-MultiBERT-L-12` | ~200 MB | slow | Strong multilingual | Non-English corpora |

> No rebuild is needed when switching the reranker — it only affects query-time reordering, not stored vectors.

---

## When to upgrade: quick decision guide

```text
Is quality good enough with nomic-embed-text + MiniLM-L-12?
├── Yes → keep defaults. Done.
│
└── No → Is it retrieval quality (missing chunks) or answer quality (bad LLM response)?
    │
    ├── Retrieval — chunks are missing or wrong:
    │   ├── Try upgrading EMBEDDINGS first:
    │   │   • On a laptop: qwen3-embedding:0.6b
    │   │   • On a cloud GPU: qwen3-embedding:8b
    │   │
    │   └── Then upgrade the RERANKER if still weak:
    │       • rank-T5-flan (or ms-marco-MultiBERT-L-12 for multilingual)
    │
    └── Answer — chunks are right, LLM output is poor:
        └── Upgrade MODEL (e.g. llama3.1:70b, qwen2.5:32b) — not embeddings.
```

---

## Hardware sizing cheat sheet

| Machine | Suggested Embedding | Suggested Reranker | Suggested LLM |
|---|---|---|---|
| **Laptop** (8 GB RAM, no GPU) | `nomic-embed-text` | `ms-marco-MiniLM-L-12-v2` | `llama3.1:8b` |
| **Workstation** (16 GB RAM, CPU only) | `qwen3-embedding:0.6b` | `rank-T5-flan` | `llama3.1:8b` |
| **Cloud GPU** (16 GB VRAM) | `qwen3-embedding:4b` | `ms-marco-MultiBERT-L-12` | `llama3.1:70b` (quantized) |
| **Cloud GPU** (24+ GB VRAM) | `qwen3-embedding:8b` | `ms-marco-MultiBERT-L-12` | `llama3.1:70b` |

> For remote Ollama (e.g. Colab GPU), also update `OLLAMA_HOST` and `BASE_URL` in `.env` — see [colabs/colab-ollam-guide.md](../colabs/colab-ollam-guide.md).

---

## Why Ollama for embeddings but **not** for reranking?

- **Ollama has `/api/embed` and `/api/embeddings`** — embedding endpoints are first-class, which is why `nomic-embed-text` etc. work seamlessly.
- **Ollama has no native `/api/rerank` endpoint** (long-standing open feature request). Reranking is a *cross-encoder* operation (query + document scored together), fundamentally different from embedding.
- **FlashRank** fills this gap with an in-process ONNX cross-encoder — fast, small, no extra server. It's the standard choice for local-only RAG stacks.

If you later want a stronger reranker (e.g. `BAAI/bge-reranker-v2-m3`), you'd either:
- Run it in-process via `sentence-transformers` (adds a Python dependency), **or**
- Host it behind a small proxy (e.g. `tiebreak-rerank`) that wraps `llama-server` and exposes a `/rerank` endpoint.

For most users, FlashRank is more than enough.

---

## Summary

| What you change | Rebuild KB needed? | Where |
|---|---|---|
| Embedding model | ✅ **Yes** (mandatory) | `RAG_EMBEDDING_MODEL` in `.env` |
| Reranker model | ❌ No | `RANKER_MODEL` in `rag/retrieval/reranker.py` |
| LLM model | ❌ No | `MODEL` in `.env` |

**Start with defaults** (`nomic-embed-text` + `ms-marco-MiniLM-L-12-v2`). Move up the table only if retrieval quality is failing you — and always remember: **changing embeddings = full rebuild**.