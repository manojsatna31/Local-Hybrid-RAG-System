# Ingestion Flow — From PDF to ChromaDB

>This document walks through every step that runs when a PDF is added to the knowledge base, with exact code references and verification tips.

---

![](/asserts/Ingestion-flow.jpg)

---

## Entry points

Three ways to trigger ingestion:

| Trigger | Where |
|---|---|
| **Directory ingest** (first boot, reload) | `KBManager.ensure_loaded()` → `IngestionService.ingest_directory("./knowledge")` |
| **Single-file upload** (UI / API) | `KBManager.add_document(path)` → `IngestionService.ingest_file(path)` |
| **Full rebuild** (reload button) | `KBManager.rebuild()` → `IngestionService.rebuild_knowledge_base("./knowledge")` |

All three converge on `IngestionService.ingest_file()` for each PDF.

---

## Step 1 — Document loading

**File:** `rag/ingestion/document_loader.py`  
**Method:** `DocumentLoader.load_pdf(file_path)`

```python
loader = PyMuPDFLayoutLoader(file_path=file_path)
documents = loader.load()
```

- Returns a **list of LangChain `Document` objects** — one per PDF page.
- Each document carries metadata:
    - `source` — absolute file path
    - `page` — 0-based page index (from PyMuPDF)
    - `file_name` — added later by `ingestion_service`

**Malformed PDFs**: `load_directory()` catches exceptions per file, logs them, and continues with a `success/failed` summary. One bad PDF never blocks the batch.

---

## Step 2 — Duplicate detection

**File:** `rag/metadata/document_hash.py`  
**Function:** `calculate_document_hash(file_path)`

- Streams the file in 8 KB chunks → **SHA-256 hex digest**.
- `DocumentRegistry.exists(hash)` checks `document_registry.json`.

| Result | Behaviour |
|---|---|
| Hash exists | Return `{documents: 0, chunks: 0, skipped: 1}` — **no loading, no embedding** |
| New file | Continue to step 3 |

> This is why re-uploading the same PDF is free — it never touches Ollama.

---

## Step 3 — Chunking

**File:** `rag/ingestion/chunk_service.py`  
**Method:** `ChunkService.split_documents(documents)`

```python
self.text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "1000")),
    chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "200")),
    length_function=len,
)
```

- **Recursive splitter** prefers natural boundaries (`\n\n`, `\n`, `. `, etc.) before falling back to character splits.
- Each chunk gets these metadata fields added:

| Field | Purpose |
|---|---|
| `chunk_index` | Position within the document |
| `chunk_id` | `"{file_name}_chunk_{index}"` — unique across KB |
| `source_file` | Bare filename (`my.pdf`) |
| `document_type` | `"unknown"` by default |
| `document_hash` | Filled in by `ingestion_service` |
| `file_name` | Filled in by `ingestion_service` |

> **Note on sizes:** the code default is `1000 / 200`, but `README.md` shows `600 / 150`. That's because `.env` overrides the defaults. Confirm `.env` matches what you expect before a full rebuild — chunk size must be decided *before* embedding, since changing it requires re-indexing.

---

## Step 4 — Embedding + storage

**File:** `rag/knowledgebase/chroma_repository.py`  
**Method:** `ChromaRepository.add_chunks(chunks)`

```python
batch_size = 50
for start in range(0, len(chunks), batch_size):
    batch = chunks[start:start + batch_size]
    self.vector_store.add_documents(batch)
```

**What happens inside `add_documents`:**

1. LangChain's `Chroma.add_texts()` is called with `embeddings=None`.
2. Chroma sees `embeddings is None` → calls `self._embedding_function.embed_documents(texts)`.
3. `self._embedding_function` is the `OllamaEmbeddings` instance stored in `ChromaRepository.__init__`:
   ```python
   self.vector_store = Chroma(
       collection_name=self.collection_name,
       embedding_function=self.embedding_service.embeddings,  # ← the wiring
       persist_directory=self.persist_directory,
   )
   ```
4. `OllamaEmbeddings.embed_documents(texts)` sends one HTTP request per batch:
   ```
   POST http://localhost:11434/api/embed
   { "model": "nomic-embed-text", "input": [chunk1, chunk2, ...] }
   ```
5. Response vectors are passed to `collection.add(ids, documents, metadatas, embeddings)`.
6. Chroma writes to `chroma_db/chroma.sqlite3` and `chroma_db/<collection-id>/data_level0.bin`.

**Why batch size 50?** Smaller batches keep peak memory low, make per-batch progress loggable, and reduce the blast radius if Ollama times out on a single request.

---

## Step 5 — Registry update

**File:** `rag/metadata/document_registry.py`  
**Method:** `DocumentRegistry.register_document(...)`

Writes one entry to `document_registry.json`:

```json
{
  "file_name": "my.pdf",
  "file_path": "knowledge/my.pdf",
  "document_hash": "a8d92f...",
  "chunk_count": 42,
  "indexed_at": "2024-11-28T10:15:30"
}
```

---

## Step 6 — Cleanup & return

`ingest_file()` returns `{documents: 1, chunks: 42, skipped: 0}`.  
`ingest_directory()` accumulates these across all PDFs and returns `{documents, chunks, skipped}` totals.

---

## What persists where

| Artifact | Location | Survives restart? |
|---|---|---|
| Chunk text + vectors | `chroma_db/` | ✅ |
| Document registry | `rag/metadata/document_registry.json` | ✅ |
| Source PDFs | `knowledge/` | ✅ |
| BM25 index | in-memory (rebuilt from Chroma on boot) | ❌ (rebuilt cheaply) |
| Ollama embedding model | Ollama daemon's model cache | ✅ |

---

## Verification checklist

After indexing, confirm everything worked:

**1. Chunk count matches expectation:**
```python
from rag.knowledgebase.chroma_repository import ChromaRepository
ChromaRepository().count()          # should equal sum of chunks across all docs
```

**2. Vectors are actually stored (not just text):**
```python
repo = ChromaRepository()
sample = repo.get_collection().get(limit=1, include=["embeddings"])
len(sample["embeddings"][0])        # → 768 for nomic-embed-text
sample["embeddings"][0][:5]         # → non-zero floats, e.g. [0.012, -0.045, ...]
```

**3. Registry has the file:**
```python
from rag.metadata.document_registry import DocumentRegistry
DocumentRegistry().list_documents()  # → contains my.pdf entry
```

**4. Ollama saw the batch (if `ollama serve` is in foreground):**
```
[GIN] POST "/api/embed"             ← one per 50-chunk batch
```

---

## Edge cases

| Scenario | Behaviour |
|---|---|
| PDF has 0 pages / is empty | `load_pdf()` returns `[]`; 0 chunks; still registered with `chunk_count: 0` |
| PDF is a duplicate | Skipped before loading — no Ollama call |
| Ollama is down | `embed_documents()` raises; ingestion stops for that batch. `KBManager.ensure_loaded()` catches it and sets `ready = False` |
| Bad batch mid-ingest | Partial chunks persist; re-running ingest picks up from the registry (already-registered docs skipped, but *incomplete* writes aren't auto-cleaned — a full `rebuild()` is the safe recovery) |
| Two processes ingest simultaneously | `KBManager._lock` serializes `ensure_loaded()`; a second process blocks until the first finishes |