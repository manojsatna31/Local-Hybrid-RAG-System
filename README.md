# Local Hybrid RAG System

> A local **Retrieval-Augmented Generation (RAG)** platform built on **Ollama, ChromaDB, Hybrid Retrieval (Vector Search + BM25)**, and **FlashRank Re-Ranking** over your own PDF knowledge base.

![Local Hybrid RAG System](asserts/Local-Hybrid-RAG-System.jpg)

![RAG flow](asserts/RAG_Flow-Q-A.gif)

**Start here:** [SETUP.md](./SETUP.md) for installation · [Colab Ollama guide](./colabs/colab-ollam-guide.md) to run Ollama on a free Colab GPU instead of locally

## What it does

![What it does](asserts/What-It-Does.png)



| Layer | Technology |
|---|---|
| LLM runtime | [Ollama](https://ollama.com) — `llama3.1:latest` by default |
| Embeddings | `nomic-embed-text` via Ollama |
| Vector store | [ChromaDB](https://www.trychroma.com), persisted in `chroma_db/` |
| Retrieval | Hybrid: vector search (semantic) + BM25 (keyword) |
| Re-ranking | FlashRank `ms-marco-MiniLM-L-12-v2` |
| Interfaces | FastAPI + web UI, Streamlit workbench, console |

## How a question is answered

![](asserts/How-A-Question-Is-Answered.png)




![RAG capabilities](asserts/RAG-Capabilities.jpg)

<details>
<summary><b><strong> Quick start</strong></b></summary>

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
</details>

## Architecture

![High-level architecture](asserts/RAG-High-Level-Architecture-Diagram.png)

| Stage | Modules | Responsibility |
|---|---|---|
| Ingestion | `rag/ingestion/` — `document_loader`, `chunk_service`, `embedding_service`, `ingestion_service` | Discover PDFs (`PyMuPDFLoader`), split into overlapping chunks (`.env`: 600 chars / 150 overlap), embed via Ollama |
| Knowledge base | `rag/knowledgebase/` — `chroma_repository`, `kb_manager` | Persist/search ChromaDB collection; load, rebuild, reset, and report KB status |
| Metadata | `rag/metadata/` — `document_hash`, `document_registry` | SHA-256 file hashes in `document_registry.json`; skip unchanged files, support per-document reindex/delete and stats |
| Retrieval | `rag/retrieval/` — `retriever`, `reranker`, `context_builder` | Hybrid vector + BM25 search, deduplication on `(source, page, MD5(normalized text))`, FlashRank re-ranking, threshold + top-N context assembly |
| Generation | `rag/generation/answer_generator` | Grounded or general-knowledge answer via Ollama's OpenAI-compatible endpoint (`BASE_URL`) |
| Orchestration | `rag/rag_service.py` | Single entry point used by both UIs and by the main application |

>Each chunk carries `source`, `file_name`, `page`, `chunk_id`, `chunk_index`, `document_hash`, and `document_type` metadata — used for citations, debugging, and traceability.

<details>
<summary><b>All architecture diagrams</b> (build pipeline, query flow, C4 views)</summary>

### Knowledge base build pipeline
![Knowledge base build pipeline](asserts/RAG-Knowledge-Base-Build-Pipeline.png)

### Query and retrieval flow
![Query and retrieval flow](asserts/RAG-Query-And-Retrival-Flow.png)

### Diagram 1 — System context (C4 Level 1)
![C4 Level 1](asserts/C4%20Level%201.png)

### Diagram 2 — Container / component (master view)
![Master view](asserts/Master-View.png)

### Diagram 3 — Query sequence (end-to-end)
![Query sequence](asserts/Query-Sequence-End‑to‑End.png)

### Diagram 4 — Ingestion pipeline
![Ingestion pipeline](asserts/Ingestion-Pipeline.png)

### Diagram 5 — Hybrid retriever internals
![Hybrid retriever internals](asserts/Hybrid-Retriever-Internals.png)

### Diagram 6 — Integration with the main application
![Integration](asserts/Integration-with-the-Main-Application.png)

### Diagram 7 — Deployment view
![Deployment view](asserts/Deployment-View.png)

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
