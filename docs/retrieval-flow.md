# Retrieval Flow — From Question to Grounded Answer

> This document walks through every stage that runs when a user asks a question, with score semantics and debugging tips.

---

![](/asserts/Retrieval-flow.jpg)

---

## Entry point

**File:** `rag/rag_service.py`  
**Method:** `RAGService.query(question)`

```python
response = rag.query("Why should a magnesium ribbon be cleaned before burning in air?")
# response.answer  → str
# response.sources → list of RetrievalResult
```

Internally this calls `retriever.retrieve()`, `reranker.rerank()`, `context_builder.filter_results()` / `.build()`, and `answer_generator.generate()`.

---

## Stage 1 — Hybrid retrieval

**File:** `rag/retrieval/retriever.py`  
**Method:** `Retriever.retrieve(question)`

Two independent searches run, then merge.

### 1a. Vector search — `_vector_search(question)`

```python
# Conceptual — actual code delegates to ChromaRepository
results = self.chroma_repository.similarity_search(query=question, k=k)
```

Inside `ChromaRepository.similarity_search()`:

```python
return self.vector_store.similarity_search_with_score(query=query, k=k)
```

**What LangChain/Chroma does:**

1. Calls `self._embedding_function.embed_query(question)` — **one HTTP call** to Ollama:
   ```
   POST http://localhost:11434/api/embed
   { "model": "nomic-embed-text", "input": ["Why should..."] }
   ```
2. Passes the returned 768-dim vector to `collection.query(query_embeddings=[vec], n_results=k)`.
3. Chroma returns `[(Document, distance), ...]`.
    - `distance` = **cosine distance** (0 = identical, 2 = opposite).
    - Converted to a similarity in `_vector_search`: `semantic = 1 / (1 + distance)`.

### 1b. BM25 search — `_bm25_search(question)`

- **Pure keyword retrieval.** The BM25 index is built *in memory* on startup from all chunk text retrieved via `chroma_repository.get_collection().get(include=["documents"])`.
- Ranks chunks by term frequency × inverse document frequency, with length normalization.
- Strong at exact matches (names, codes, identifiers) that embeddings blur.

### 1c. Merge

- Both result lists are deduplicated on `(source, page, MD5(normalized_text))`.
- Combined via reciprocal-rank fusion or score normalization (implementation detail in `retriever.py`).
- Output: a unified candidate list, each candidate carrying:
    - `text`, `metadata`
    - `hybrid_score` (combined)
    - `semantic_score`, `keyword_score` (component scores, useful for debugging)

---

## Stage 2 — Re-ranking

**File:** `rag/retrieval/reranker.py`  
**Method:** `Reranker.rerank(question, candidates)`

```python
reranked = rag.reranker.rerank(question, retrieval_results)
```

- Model: **FlashRank `ms-marco-MiniLM-L-12-v2`** (cross-encoder, ONNX, runs locally).
- Input: the merged candidates + the original question.
- Each candidate is re-scored with a **full query–document interaction** — much more accurate than embedding cosine similarity.
- Adds a `rerank_score` field; candidates are re-sorted by it.
- Typical range: 0.0 – 1.0. Anything below ~0.15 is usually noise.

**Why a reranking stage?** The `hybrid_score` merges two *very different* signals (vector distance ≠ BM25 score). FlashRank normalizes both into a single comparable relevance score. It's the single biggest quality improvement in the pipeline.

---

## Stage 3 — Context building

**File:** `rag/retrieval/context_builder.py`  
**Methods:** `filter_results(reranked)` and `build(reranked)`

- `filter_results()` drops candidates below a threshold and enforces a top-N cap.
- `build()` assembles the surviving chunks into one structured string:

```
[Source 1: filename.pdf, page 42]
<chunk text>

[Source 2: filename.pdf, page 17]
<chunk text>
...
```

- This string is what gets injected into the LLM prompt.
- The `sources` list returned to the caller contains the *filtered* chunks — so the UI shows exactly what the LLM saw.

---

## Stage 4 — Answer generation

**File:** `rag/generation/answer_generator.py`  
**Method:** `AnswerGenerator.generate(question, context)`

- Sends `{system prompt, context, question}` to the LLM via Ollama's OpenAI-compatible endpoint (`BASE_URL`, default `http://localhost:11434/v1`).
- Default model: `llama3.1:latest` (from `MODEL` env var).
- System prompt instructs the model to answer **from the context** and say so when the context is insufficient.

**Return type:** `RAGResponse`

```python
response.answer   # str — the LLM's answer
response.sources  # list[RetrievalResult]
                  # each: .text, .metadata, .hybrid_score, .rerank_score, .chunk_id
```

---

## Score semantics reference

| Score | Range | Meaning | Better |
|---|---|---|---|
| `distance` (from Chroma) | 0 – 2 (cosine) | Vector distance | **Lower** |
| `semantic_score` | 0 – 1 | `1 / (1 + distance)` | Higher |
| `keyword_score` | varies | BM25 score | Higher |
| `hybrid_score` | 0 – 1 | Weighted merge of the above | Higher |
| `rerank_score` | 0 – 1 | FlashRank cross-encoder output | **Higher** |

**Which score to trust?** Always `rerank_score` for final decisions. `hybrid_score` is a *recall* aid (finds candidates); `rerank_score` is the *precision* signal (picks winners).

---

## Debugging tips

**1. Compare vector vs. BM25 hit counts**  
If BM25 returns 0 but vector returns 20 — the query has no exact matches (fine). If vector returns 0 — embedding is broken (see `docs/embedding-internals.md`).

**2. Inspect hybrid vs. rerank ordering**  
A chunk with high `hybrid_score` but low `rerank_score` was a false-positive candidate. High `rerank_score` on something with low `hybrid_score` means FlashRank rescued a chunk the initial retrievers missed — a good sign.

**3. The `rag_ui.py` Streamlit workbench shows all of this live** — the *Retrieval Funnel* (Vector → BM25 → Merged → Reranked → Used) is the fastest way to spot a broken stage.

**4. If answers look worse after adding documents** — the top-N cap may be cutting off relevant chunks. Check the *Used* count in the funnel against `rerank_score` values in the debug panel.

---

## The one line to remember

```python
# rag_ui.py
vector_results = rag.retriever._vector_search(question)
```

Inside `_vector_search`, if you ever see a manual `embedding_service.embed_text(question)` **followed by** `chroma_repository.similarity_search(question, k)` — that's a **double embedding bug**. Chroma embeds the query itself; calling `embed_text()` first wastes an Ollama round-trip. The correct pattern is to pass the raw string to `similarity_search()`, as the current code does.