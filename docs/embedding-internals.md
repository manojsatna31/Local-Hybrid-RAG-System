# Embedding Internals — How Chroma Fires Ollama and How to Prove It

> *A common question:* **Is** `EmbeddingService` actually being used — during ingest *and* during search?"
> 
> *The short answer:* **yes, implicitly, via Chroma's `embedding_function`**.
> 
> This document explains the exact call chain and gives four ways to verify it.

---
![](/asserts/Embeding-Flow.jpg)

---

## The wiring

**File:** `rag/knowledgebase/chroma_repository.py`

```python
self.vector_store = Chroma(
    collection_name=self.collection_name,
    embedding_function=self.embedding_service.embeddings,   # ← key line
    persist_directory=self.persist_directory,
)
```

`Chroma.__init__` stores this object as `self._embedding_function`. It's not called yet — it's only invoked lazily on the first `add_documents()` or `similarity_search*()` call.

---

## Call chain — ingest

```
IngestionService.ingest_file()
  └─ ChromaRepository.add_chunks(chunks)
      └─ vector_store.add_documents(batch)                     # langchain_chroma.Chroma
          └─ Chroma.add_texts(texts, metadatas, ids, embeddings=None)
              └─ embeddings is None → Chroma generates them:
                 self._embedding_function.embed_documents(texts)
                     │
                     ▼
                 OllamaEmbeddings.embed_documents(texts)
                     │
                     ▼
                 HTTP POST http://localhost:11434/api/embed
                 { "model": "nomic-embed-text", "input": [chunk1, chunk2, ...] }
                     │
                     ▼
                 ← { "embeddings": [[0.12, -0.04, ...], ...] }
                     │
                     ▼
              collection.add(ids, documents, metadatas, embeddings)
```

## Call chain — query

```
Retriever._vector_search(query, k)
  └─ ChromaRepository.similarity_search(query, k)
      └─ vector_store.similarity_search_with_score(query, k)
          └─ Chroma.similarity_search_with_score(...)
              ├─ q_vec = self._embedding_function.embed_query(query)
              │     │
              │     ▼
              │  HTTP POST /api/embed (single input)
              │
              └─ collection.query(query_embeddings=[q_vec], n_results=k)
```

**Key insight:** `EmbeddingService.embed_text()` and `EmbeddingService.embed_texts()` are **not in this path**. Chroma calls `.embed_query()` / `.embed_documents()` on the LangChain `Embeddings` object directly. That's why those two methods look like dead code — for Chroma's auto-embed flow, they are.

---

## Four ways to prove embedding fires

### Method A — Check stored vectors exist (30 seconds, no code change)

```python
from rag.knowledgebase.chroma_repository import ChromaRepository

repo = ChromaRepository()
sample = repo.get_collection().get(limit=1, include=["embeddings", "metadatas"])

vec = sample["embeddings"][0]
print("dimension :", len(vec))        # → 768 for nomic-embed-text
print("first 5   :", vec[:5])         # → non-zero floats
```

If dim = 768 and values are non-zero → **storage-path embedding worked**. Chroma cannot store a vector it never received.

### Method B — Watch Ollama's own logs (fastest)

Run `ollama serve` in foreground. Then:

| Action | Expected log line |
|---|---|
| Reload KB | One `POST /api/embed` per 50-chunk batch |
| Ask a question | One `POST /api/embed` (single input) |

**No embed POST on query = the retriever is bypassing Chroma.** That's the bug to hunt.

### Method C — Enable httpx debug logging (verbose)

Add to `rag_ui.py` before `get_rag()`:

```python
import logging
logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.DEBUG)
```

Every embed call prints:
```
INFO httpx: HTTP Request: POST http://localhost:11434/api/embed "HTTP/1.1 200 OK"
```

### Method D — Logging subclass (definitive, recommended)

Add this to `rag/ingestion/embedding_service.py`:

```python
import time

class _LoggingEmbeddings(OllamaEmbeddings):
    """Thin subclass that logs every embed call — proves both paths fire."""

    def embed_query(self, text: str) -> list[float]:
        t0 = time.perf_counter()
        logger.info(f"[EMBED] embed_query len={len(text)}")
        vec = super().embed_query(text)
        logger.info(f"[EMBED] embed_query done in {time.perf_counter()-t0:.2f}s dim={len(vec)}")
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        t0 = time.perf_counter()
        logger.info(f"[EMBED] embed_documents count={len(texts)}")
        vecs = super().embed_documents(texts)
        logger.info(
            f"[EMBED] embed_documents done in {time.perf_counter()-t0:.2f}s "
            f"count={len(vecs)} dim={len(vecs[0]) if vecs else 0}"
        )
        return vecs
```

Then in `EmbeddingService.__init__`:

```python
self.embeddings = _LoggingEmbeddings(
    model=self.model_name,
    base_url=self.base_url,
)

# Fail fast if Ollama or the model is missing
try:
    probe = self.embeddings.embed_query("ping")
    logger.info(f"[EMBED] startup probe OK (dim={len(probe)})")
except Exception:
    logger.exception(
        "Embedding backend unreachable — is Ollama running and "
        f"'{self.model_name}' pulled? Try: ollama pull {self.model_name}"
    )
    raise
```

After a reload + one query, your log will contain:

```
[EMBED] embed_documents count=50
[EMBED] embed_documents done in 2.34s count=50 dim=768
[EMBED] embed_documents count=50
[EMBED] embed_documents done in 2.11s count=50 dim=768
[EMBED] embed_query len=64
[EMBED] embed_query done in 0.18s dim=768
```

| Observation | Diagnosis |
|---|---|
| `embed_documents` lines only | ✅ Ingest embeds · ❌ Search path bypassing Chroma — check `retriever._vector_search` |
| `embed_query` line per question | ✅ Search path embeds |
| Nothing at all | ❌ `EmbeddingService.__init__` failed silently — check startup probe |

---

## The dead-code note

`EmbeddingService.embed_text()` and `EmbeddingService.embed_texts()` are currently **unused** — Chroma calls `.embed_query()` / `.embed_documents()` directly. Two options:

**Option A — Delete them.** Cleanest. Chroma owns the embedding flow; nothing calls these methods.

**Option B — Keep them and add a comment.** If you plan to add a non-Chroma path later (e.g., custom vector store), keeping them as a wrapper is fine. Add:

```python
def embed_text(self, text: str) -> list[float]:
    """
    Explicit embedding call for callers that don't go through Chroma.

    NOTE: ChromaRepository uses Chroma's embedding_function directly —
    Chroma calls embed_query()/embed_documents() on the OllamaEmbeddings
    object without going through this method. This is retained for
    non-Chroma code paths (tests, custom retrievers).
    """
    return self.embeddings.embed_query(text)
```

**Do not** try to call `embed_text()` from `retriever._vector_search()` and then pass the vector to `similarity_search(query=...)` — that produces a **double embedding** (one manual, one by Chroma). The correct pattern is already in place: pass the raw query string and let Chroma embed it.

---

## One-line health check

```python
# Should return a 768-dim vector in < 1 second
from rag.ingestion.embedding_service import EmbeddingService
len(EmbeddingService().embeddings.embed_query("ping"))
```