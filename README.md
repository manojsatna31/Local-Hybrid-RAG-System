# Local Hybrid RAG System

![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama&logoColor=white)
![BM25](https://img.shields.io/badge/BM25-Keyword%20Search-blue)
![Nomic Embed](https://img.shields.io/badge/Nomic_embed-Embeddings-5B8DEF)
![FlashRank](https://img.shields.io/badge/FlashRank-Cross--Encoder-6E56CF)
![Hybrid](https://img.shields.io/badge/Retrieval-Hybrid%20%7C%20Vector%20%2B%20BM25-9333EA)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6B6B)
![LangChain](https://img.shields.io/badge/LangChain-RAG%20Orchestration-1C3C3C?logo=langchain&logoColor=white)



> A local **Retrieval-Augmented Generation (RAG)** platform built on **Ollama, ChromaDB, Hybrid Retrieval (Vector Search + BM25)**, and **FlashRank Re-Ranking** over your own PDF knowledge base.

---

![Local Hybrid RAG System](asserts/Local-Hybrid-RAG-System.jpg)

---

![RAG flow](asserts/RAG_Flow-Q-A.gif)



---

![RAG capabilities](asserts/RAG-Capabilities.jpg)

---
## What it does

![What it does](asserts/What-It-Does.png)

---

## How a question is answered

![](asserts/How-A-Question-Is-Answered.png)

---

**Start here:** [SETUP.md](./SETUP.md) for installation · [Colab Ollama guide](./colabs/colab-ollam-guide.md) to run Ollama on a free Colab GPU instead of locally


| Layer | Technology |
|---|---|
| LLM runtime | [Ollama](https://ollama.com) — `llama3.1:latest` by default |
| Embeddings | `nomic-embed-text` via Ollama |
| Vector store | [ChromaDB](https://www.trychroma.com), persisted in `chroma_db/` |
| Retrieval | Hybrid: vector search (semantic) + BM25 (keyword) |
| Re-ranking | FlashRank `ms-marco-MiniLM-L-12-v2` |
| Interfaces | FastAPI + web UI, Streamlit workbench, console |


---

## Architecture

![High-level architecture](asserts/RAG-High-Level-Architecture-Diagram.png)


---

### Knowledge Base Generation Pipeline
![Knowledge base build pipeline](asserts/RAG-Knowledge-Base-Build-Pipeline.png)

This phase prepares and indexes your raw content before any user query arrives, ensuring retrieval is fast, accurate, and ready for hybrid search.

* **Step 1 — Your Knowledge Base → Chunking (*Chunking method?*) → Documents**
    * **What it does:** Raw source materials (books, PDFs, manuals, articles, or internal files) are split into smaller, self-contained **Documents** (chunks) using a chosen chunking strategy (such as fixed-size, recursive, semantic, or structure/heading-aware splitting). Choosing the right chunking method balances preserving enough surrounding context against keeping chunks focused on a single idea.
    * **How it helps the next step:** Clean, appropriately sized chunks prevent noisy or oversized passages from diluting semantic meaning and keep retrieved units compact enough to fit comfortably into downstream ranking and LLM context windows.

* **Step 2 — Embed Documents (*Choice of embeddings?*) → Embedding Model → Embed Documents**
    * **What it does:** Each text chunk is passed through an **Embedding model** (selected based on domain fit, language support, and dimensionality/latency trade-offs) to generate a dense numerical vector representation capturing the chunk's semantic meaning.
    * **How it helps the next step:** Converting text into dense vectors makes it possible to measure conceptual similarity mathematically rather than relying only on exact word matches.

* **Step 3 — Knowledge Base (*Vector DB & BM25 Index*)**
    * **What it does:** The generated embeddings, chunk text, and metadata are stored in a **Vector Database** for semantic similarity search, while the chunk text is simultaneously indexed in a **Document Text Index (BM25)** for lexical/keyword search.
    * **How it helps the next step:** Maintaining both indexes side by side gives the production retriever two complementary search signals—semantic meaning from the Vector Database and exact term/keyword matching from the BM25 index.

---

### Retrieval Process - Build Context from Knowledge Base → LLM → Answer
![Query and retrieval flow](asserts/RAG-Query-And-Retrival-Flow.png)
This phase runs at query time and is divided into **1. Retriever (Hybrid Search & Re-ranking)** and **2. Reader & Generation**.

### Stage 1: Retriever (Hybrid Search & Re-ranking)

* **User Query → Step 1: Embedding Model (*Embed user query*) → Vector Search (*Query Vector Database*)**
    * **What it does:** The incoming **User Query** is converted into a query vector using the **Embedding model** and used to query the **Vector Database** (**Vector Search**), retrieving chunks whose vectors are closest in semantic space—even when phrasing or synonyms differ from the source text.
    * **How it helps the next step:** It surfaces conceptually relevant candidates that pure keyword search might miss, providing the semantic half of the hybrid retrieval pool.

* **User Query → Step 2: BM25 Search (*Keyword Match* → *Query Document text index*)**
    * **What it does:** In parallel, the **User Query** is matched against the **Document text index** using **BM25 Search**, ranking chunks by exact term frequency, inverse document frequency, and document length normalization.
    * **How it helps the next step:** It captures exact keywords, identifiers, codes, names, or specific terminology that dense embeddings can sometimes blur or overlook, supplying the lexical half of the hybrid candidate set.

* **Step 3: Merged (*Vector & BM25 Search*)**
    * **What it does:** Results from **Vector Search** and **BM25 Search** are combined and deduplicated (for example, via reciprocal rank fusion or score normalization) into a single unified list of candidate documents.
    * **How it helps the next step:** Merging both result sets brings together semantic breadth and exact keyword precision in one candidate pool, though raw scores from two different search methods are not yet uniformly re-ordered for final reading.

* **Step 4: FlashRank Re-ranking (*FlashRank Re-ranker* — *Re-scoring merged documents*)**
    * **What it does:** The merged candidate documents are passed through the **FlashRank Re-ranker**, which evaluates each candidate against the user query more closely and assigns updated relevance scores/rankings (`#1`, `#2`, `#3`...).
    * **How it helps the next step:** It pushes the genuinely most relevant chunks to the top and down-ranks tangential or noisy matches from either initial retriever, improving what gets selected for context assembly.

* **Step 5: Context Build (*Final result of FlashRank re-ranking*)**
    * **What it does:** Takes the top-ranked documents produced by **FlashRank Re-ranking** (shown with their relevance ordering/scores) and assembles them into a structured, clean **Context** payload.
    * **How it helps the next step:** It delivers a focused, high-signal set of reference passages ready to ground the LLM's response without overwhelming the prompt with redundant or low-value text.


### Stage 2: Reader & Generation

* **Step 6: LLM Prompt (*Send Context + Question to LLM*)**
    * **What it does:** Combines the assembled **Context** from Step 5 and the original **User Query** into a formatted **LLM Prompt** (incorporating system instructions, grounding rules, and query/context placement).
    * **How it helps the next step:** It gives the language model both the exact question to answer and the curated factual evidence to draw from in a single coherent instruction.

* **Step 7: LLM (*Generate*) → LLM Answer (*Final Answer*)**
    * **What it does:** The **LLM** processes the constructed prompt, synthesizes the relevant facts from the provided context to address the user's question, and **Generates** the **LLM Answer** (**Final Answer**).
    * **How it helps the next step (end of pipeline):** It produces the clear, context-grounded response returned to the user, completing the end-to-end flow from knowledge base preparation to final answer.

---
## Behind the Scenes — Upload & Search Flows

The architecture diagrams above show *what* happens. This section shows *exactly what happens in code* for the two flows that matter most: indexing a PDF, and answering a question.

### 📤 Upload flow — indexing a PDF into the knowledge base

```bash
PDF file (knowledge/my.pdf or uploaded via UI)
   │
   ▼ ① DocumentLoader.load_pdf()              rag/ingestion/document_loader.py
      • PyMuPDFLayoutLoader parses the PDF → one LangChain Document per page
      • Each Document carries {source, page, file_name}
   │
   ▼ ② IngestionService.ingest_file()          rag/ingestion/ingestion_service.py
      • calculate_document_hash(pdf) → SHA-256 of raw file bytes
      • DocumentRegistry.exists(hash)? ── yes ──▶ SKIP (already indexed)
      │ no
      ▼ ③ ChunkService.split_documents()      rag/ingestion/chunk_service.py
         • RecursiveCharacterTextSplitter (RAG_CHUNK_SIZE=600, OVERLAP=150)
         • Adds chunk_id, chunk_index, document_hash, source_file, page metadata
      │
      ▼ ④ ChromaRepository.add_chunks()        rag/knowledgebase/chroma_repository.py
         • Batches of 50 → vector_store.add_documents(batch)
      │
      ▼ ⑤ Chroma (embedding_function=OllamaEmbeddings(...))
         • Chroma internally calls embedding_function.embed_documents(texts)
         • → HTTP POST http://localhost:11434/api/embed {model: nomic-embed-text}
         • ← 768-dim vector per chunk
         • → collection.add(ids, documents, metadatas, embeddings)
      │
      ▼ ⑥ DocumentRegistry.register_document()  rag/metadata/document_registry.py
         • Writes {hash, file_name, chunk_count} to document_registry.json
   │
   ▼ ✅ Persisted: chunk text + vectors in chroma_db/, registry in document_registry.json
```

### 🔍 Search flow — answering a question

```bash
User question
│
▼ ① RAGService.query(question)              rag/rag_service.py
│
▼ ② Retriever.retrieve(question)            rag/retrieval/retriever.py
├─ _vector_search(question)
│    • Chroma.similarity_search_with_score(query, k)
│    • Chroma internally calls embedding_function.embed_query(query)
│    • → HTTP POST /api/embed (single input) → 768-dim query vector
│    • → collection.query(query_embeddings=[vec], n_results=k)
│    • ← top-k (Document, distance) pairs
│
├─ _bm25_search(question)
│    • BM25 over in-memory chunk text (built from Chroma documents)
│    • ← top-k keyword-ranked chunks
│
└─ merge + dedupe on (source, page, MD5(normalized text))
• Reciprocal-rank fusion / score normalization
• ← unified candidate pool
│
▼ ③ Reranker.rerank(question, candidates)   rag/retrieval/reranker.py
• FlashRank ms-marco-MiniLM-L-12-v2 cross-encoder re-scores each candidate
• ← candidates sorted by rerank_score
│
▼ ④ ContextBuilder.filter_results() / .build()  rag/retrieval/context_builder.py
• Threshold + top-N → structured "Context" string
│
▼ ⑤ AnswerGenerator.generate(question, context)  rag/generation/answer_generator.py
• Ollama OpenAI-compatible endpoint (BASE_URL) → llama3.1
• ← grounded answer + sources[] (each with hybrid_score, rerank_score)
│
▼ ✅ { answer, sources[] }
```

---


| Stage | Modules | Responsibility |
|---|---|---|
| Ingestion | `rag/ingestion/` — `document_loader`, `chunk_service`, `embedding_service`, `ingestion_service` | Discover PDFs (`PyMuPDFLoader`), split into overlapping chunks (`.env`: 600 chars / 150 overlap), embed via Ollama |
| Knowledge base | `rag/knowledgebase/` — `chroma_repository`, `kb_manager` | Persist/search ChromaDB collection; load, rebuild, reset, and report KB status |
| Metadata | `rag/metadata/` — `document_hash`, `document_registry` | SHA-256 file hashes in `document_registry.json`; skip unchanged files, support per-document reindex/delete and stats |
| Retrieval | `rag/retrieval/` — `retriever`, `reranker`, `context_builder` | Hybrid vector + BM25 search, deduplication on `(source, page, MD5(normalized text))`, FlashRank re-ranking, threshold + top-N context assembly |
| Generation | `rag/generation/answer_generator` | Grounded or general-knowledge answer via Ollama's OpenAI-compatible endpoint (`BASE_URL`) |
| Orchestration | `rag/rag_service.py` | Single entry point used by both UIs and by the main application |

>Each chunk carries `source`, `file_name`, `page`, `chunk_id`, `chunk_index`, `document_hash`, and `document_type` metadata — used for citations, debugging, and traceability.

---



### Quick start

Full step-by-step instructions, verification checks, and troubleshooting are in **[SETUP.md](./SETUP.md)**. The short version:

```bash
ollama pull llama3.1:latest
ollama pull nomic-embed-text

python -m venv .venv          # then activate it (see SETUP.md)
python -m pip install -r requirements.txt
cp .env.example .env          # Windows: Copy-Item .env.example .env

# put PDFs in knowledge/, then run one interface:
python rag_fastapi.py         # web UI + API → http://127.0.0.1:8000
# or: streamlit run rag_ui.py
# or: python -m rag.test_rag
```

No local GPU? Run Ollama in Google Colab and point `.env` at its public URL — see the [Colab guide](./colabs/colab-ollam-guide.md).

## Interfaces

| Interface | Command | Use it for |
|---|---|---|
| **FastAPI + web UI** | `python rag_fastapi.py` | Normal use: ask questions, upload/reindex/delete PDFs, browse indexed documents at <http://127.0.0.1:8000> |
| **Streamlit workbench** | `streamlit run rag_ui.py` | Debugging retrieval: vector/BM25/merged/re-ranked counts, scores, timings, final context, downloadable answer/sources |
| **Console** | `python -m rag.test_rag` | Quick terminal test; type `q` to exit |

<details>
<summary><b>FastAPI endpoints</b></summary>

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Main browser UI (`/rag` serves `index.html`) |
| `GET` | `/status` | Knowledge-base status |
| `GET` | `/documents` | Indexed document list |
| `GET` | `/documents/stats` | Registry statistics |
| `POST` | `/documents/upload` | Upload and index a PDF |
| `POST` | `/documents/{name}/reindex` | Reindex one document |
| `DELETE` | `/documents/{name}?delete_file=true` | Remove index entry, optionally the PDF |
| `POST` | `/reload` | Rebuild/reload the knowledge base |
| `POST` | `/query` | Run a complete query |
| `POST` | `/query/stream` | Stream stages and the final result |

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the main topic of the documents?"}'
```

</details>

## Project structure

```text
.
├── .env.example          # environment variable template
├── .gitignore            # files excluded from version control
├── LICENSE
├── README.md
├── SETUP.md
├── index.html            # browser UI served by FastAPI
├── logging_setup.py      # shared application logging configuration
├── rag_fastapi.py        # FastAPI API
├── rag_ui.py             # Streamlit workbench
├── requirements.txt      # Python package dependencies
├── asserts/              # documentation diagrams and images
├── docs/
│   ├── embedding-internals.md   # how Chroma embeds + verification
│   ├── ingestion-flow.md        # upload → index walkthrough
│   ├── model-selection.md       # ★ NEW — embedding & reranker model choices
│   └── retrieval-flow.md        # question → answer walkthrough
├── colabs/
│   ├── colab-ollam.ipynb      # notebook to run Ollama on a Google Colab GPU
│   └── colab-ollam-guide.md   # setup instructions for the Colab notebook
├── knowledge/            # source PDF knowledge base
│   ├── Class-9-Ncert-Book-Science.pdf
│   ├── Class-9-Ncert-Book-Social-Science.pdf
│   ├── Class-10-Ncert-Book-Science.pdf
│   ├── Class-10-Ncert-Book-Social-Science.pdf
│   ├── Class-11-Ncert-Book-Chemistry.pdf
│   └── Class-11-Ncert-Book-Physics.pdf
└── rag/
    ├── __init__.py
    ├── Help.txt
    ├── rag_service.py
    ├── test_embedding.py
    ├── test_rag.py
    ├── generation/       # answer generation
    │   ├── __init__.py
    │   └── answer_generator.py
    ├── ingestion/        # document loading, chunking, embeddings
    │   ├── __init__.py
    │   ├── chunk_service.py
    │   ├── document_loader.py
    │   ├── embedding_service.py
    │   └── ingestion_service.py
    ├── knowledgebase/    # ChromaDB repository and KB manager
    │   ├── __init__.py
    │   ├── chroma_repository.py
    │   └── kb_manager.py
    ├── metadata/         # document hashes and registry
    │   ├── __init__.py
    │   ├── document_hash.py
    │   ├── document_registry.json
    │   └── document_registry.py
    ├── model/            # document, chunk, and response types
    │   ├── __init__.py
    │   ├── chunk.py
    │   ├── document.py
    │   ├── rag_response.py
    │   ├── retrieval_result.py
    │   └── search_result.py
    └── retrieval/        # hybrid retrieval, reranking, context building
        ├── __init__.py
        ├── context_builder.py
        ├── reranker.py
        └── retriever.py
```

### Run the Colab notebook

1. Upload [`colabs/colab-ollam.ipynb`](./colabs/colab-ollam.ipynb) to [Google Colab](https://colab.research.google.com).
2. Select **Runtime → Change runtime type → GPU**.
3. Run the notebook cells from top to bottom, then use the generated `PUBLIC_URL` in your `.env`.

See the [Colab guide](./colabs/colab-ollam-guide.md) for detailed steps and troubleshooting.

## Configuration

All settings live in `.env`; defaults work for a standard local Ollama install. The variables you are most likely to change:

| Variable | Default | Change it when |
|---|---|---|
| `MODEL` | `llama3.1:latest` | Using a different chat model (pull it first) |
| `BASE_URL` | `http://localhost:11434/v1` | Ollama runs elsewhere, e.g. Colab: `<PUBLIC_URL>/v1` |
| `OLLAMA_HOST` | `http://localhost:11434` | Same as above, **without** `/v1`: `<PUBLIC_URL>` |
| `RAG_EMBEDDING_MODEL` | `nomic-embed-text` | Changing embeddings (requires rebuilding the KB) |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `600` / `150` | Tuning chunking (requires rebuilding the KB) |

Retrieval weights, top-K, score thresholds, FlashRank model, paths, and logging are documented with the full `.env` example in [SETUP.md](./SETUP.md#step-4--configure-env).

## Managing documents

- **Filesystem:** copy PDFs into `knowledge/`, then reload from the UI or `rag.reload()`.
- **Upload:** use either UI — the PDF is saved to `knowledge/` and indexed.
- **Reindex/delete one document:** use the web UI (or the API endpoints above); only that document's chunks and registry entry are touched.
- **Full rebuild:** reload action in the UI, or stop the app and delete `chroma_db/`.

## Integration with the main application

The RAG engine also runs inside the larger agent application, where retrieval is one stage before MCP tools and the LLM:

```text
User question → RAG retrieval → MCP tool check → LLM → final response
```

```python
context, sources = rag.retrieve_context(question)
send_messages.append(context)   # inject before the final LLM call
```

## Documentation

| Document | Covers |
|---|---|
| [SETUP.md](./SETUP.md) | Install, configure, run, verify, troubleshoot |
| [colabs/colab-ollam-guide.md](./colabs/colab-ollam-guide.md) | Run Ollama on Colab GPU + Cloudflare Tunnel, connect this app to it |
| [docs/ingestion-flow.md](./docs/ingestion-flow.md) | Behind the scenes: PDF → chunks → embeddings → ChromaDB |
| [docs/retrieval-flow.md](./docs/retrieval-flow.md) | Behind the scenes: question → hybrid search → rerank → answer |
| [docs/embedding-internals.md](./docs/embedding-internals.md) | How Chroma's `embedding_function` fires + 4 verification methods |
| [docs/model-selection.md](./docs/model-selection.md) | Default models, alternatives, hardware tiers, switching guide |
