
# Local Hybrid RAG System

> A local **Retrieval-Augmented Generation (RAG)** platform built on **Ollama, ChromaDB, Hybrid Retrieval (Vector Search + BM25)**, and **FlashRank Re-Ranking**, operating over a local document knowledge base.

---
![](asserts/Local-Hybrid-RAG-System.jpg)
---

> The system ingests PDF documents, converts them into semantically searchable chunks, stores embeddings in a persistent vector store, and retrieves the most relevant context before generating grounded answers.

---

![](asserts/RAG.gif)

---

The architecture combines multiple retrieval strategies to improve relevance and reduce hallucinations:

- **Vector** Search identifies semantically similar content using embeddings.
- **BM25** Search retrieves keyword and phrase-based matches.
- Hybrid Retrieval merges both result sets to improve recall.
- **FlashRank** Re-Ranking reorders candidates based on question relevance.
- Context Builder constructs the final context supplied to the LLM.
- Grounded Answer Generation produces responses using retrieved document evidence whenever relevant context exists.
- General Knowledge Fallback automatically shifts to model knowledge when the knowledge base does not contain sufficient information.
- Metadata-Aware Retrieval preserves source document, page, and chunk information for traceability and debugging.
- Standalone and Integrated Operation allows the RAG engine to function independently or as part of a larger application that also includes MCP tools and direct LLM interaction.



---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [High-Level Architecture](#high-level-architecture)
- [Project Structure](#project-structure)
- [Component Details](#component-details)
  - [Document Loader](#document_loaderpy)
  - [Chunk Service](#chunk_servicepy)
  - [Embedding Service](#embedding_servicepy)
  - [Chroma Repository](#chroma_repositorypy)
  - [KB Manager](#kb_managerpy)
  - [Document Registry](#document-registry)
- [Hybrid Retriever](#hybrid-retriever)
- [Re-Ranking](#flashrank-re-ranking)
- [Context Building](#context-builder)
- [Answer Generation](#answer-generation)
- [Metadata Schema](#metadata-schema)
- [Configuration](#configuration)
- [Installation and First Run](#installation-and-first-run)
- [Running the RAG Standalone](#running-the-rag-standalone)
- [Adding New Documents](#adding-new-documents)
- [Integration with the Main Application](#integration-with-the-main-application)
- [Troubleshooting](#troubleshooting)

---

## Overview
The RAG system transforms a collection of local PDF documents into a searchable knowledge base capable of answering natural language questions using document-grounded evidence

The ingestion pipeline begins by loading PDF documents from a designated knowledge directory. Documents are parsed, split into overlapping chunks, enriched with metadata, converted into vector embeddings using Ollama embedding models, and stored in ChromaDB for persistent retrieval.
During query execution, the system performs a multi-stage retrieval workflow:

1. Generate an embedding for the user question.
2. Execute semantic vector search against ChromaDB.
3. Execute BM25 keyword search against the indexed chunks.
4. Merge and deduplicate retrieval candidates.
5. Apply weighted hybrid scoring.
6. Re-rank candidates using FlashRank.
7. Filter low-quality results.
8. Build a context package from the highest-ranked chunks.
9. Generate a grounded answer using the selected LLM.
10. Return associated source metadata for explainability.
To improve reliability, the system includes:

- Hybrid retrieval fusion.
- Deduplication of overlapping results.
- Re-ranking based on actual question relevance.
- Configurable score thresholds.
- Context-size controls.
- Source tracking and debugging support.
- Persistent vector storage.
- Knowledge-base reload capability.
- Interactive testing via console and Streamlit workbench.
The architecture is intentionally modular so that ingestion, retrieval, re-ranking, context construction, and answer generation can evolve independently without affecting the overall workflow.


    | Layer | Technology |
    |---|---|
    | LLM Runtime | [Ollama](https://ollama.com) |
    | Vector Store | [ChromaDB](https://www.trychroma.com) |
    | Retrieval | Hybrid: Vector + BM25 |
    | Re-ranking | FlashRank |
    | Knowledge Source | Local PDF documents |


---

## Key Features

![](asserts/RAG-Key-Features.png)

---

## High-Level Architecture

### High-Level Architecture Diagram

![](/asserts/RAG-High-Level-Architecture-Diagram.png)



### Knowledge Base Build Pipeline


![](/asserts/RAG-Knowledge-Base-Build-Pipeline.png)


### Query And Retrival Flow

![](/asserts/RAG-Query-And-Retrival-Flow.png)

---

## Project Structure

```text
.
├── .env
├── requirements.txt
├── rag_ui.py
├── logging_setup.py
├── knowledge/
├── chroma_db/
├── SETUP.md
│
rag/
│
├── ingestion/
│   ├── document_loader.py
│   ├── chunk_service.py
│   ├── embedding_service.py
│   └── ingestion_service.py
│
├── knowledgebase/
│   ├── chroma_repository.py
│   └── kb_manager.py
│
├── metadata/
│   ├── document_hash.py
│   └── document_registry.py
│
├── retrieval/
│   ├── retriever.py
│   ├── reranker.py
│   └── context_builder.py
│
├── generation/
│   └── answer_generator.py
│
├── model/
│   ├── document.py
│   ├── chunk.py
│   ├── retrieval_result.py
│   ├── search_result.py
│   └── rag_response.py
│
├── rag_service.py
├── test_rag.py
└── test_embedding.py
```

---

## Component Details

### `document_loader.py`

**Responsibilities**

- Discover PDF files
- Load PDF content
- Preserve metadata

**Loader:** `PyMuPDFLoader`
**Output:** LangChain `Document` objects

---

### `chunk_service.py`

**Responsibilities**

- Split documents into chunks
- Generate chunk metadata
- Preserve page information

**Configuration**

| Variable | Default |
|---|---|
| `RAG_CHUNK_SIZE` | `1000` characters |
| `RAG_CHUNK_OVERLAP` | `200` characters |

The repository `.env` currently overrides these defaults to `600` and `150`.

**Output:** Chunked documents

---

### `embedding_service.py`

**Responsibilities**

- Generate embeddings
- Connect to Ollama

**Configuration**

| Variable | Value |
|---|---|
| `RAG_EMBEDDING_MODEL` | `nomic-embed-text` |
| Ollama Host | `http://localhost:11434` |

---

### `chroma_repository.py`

**Responsibilities**

- Store chunks
- Load the knowledge base
- Perform similarity search
- Manage collections

**Configuration**

| Variable | Default |
|---|---|
| `RAG_CHROMA_PATH` | `./chroma_db` |
| `RAG_COLLECTION_NAME` | `knowledge_base` |

---

### `kb_manager.py`

**Responsibilities**

- Manage the knowledge base lifecycle

**Methods**

| Method | Description |
|---|---|
| `ensure_loaded()` | Load the KB if not already loaded |
| `rebuild()` | Clear and rebuild the KB from source documents |
| `status()` | Report current KB state |
| `reset()` | Clear and reinitialize |

---

### Document Registry

**Storage:** `rag/metadata/document_registry.json`

The registry stores document file names, source paths, SHA-256 document hashes,
chunk counts, and indexing timestamps. It is used to:

- Prevent duplicate ingestion of unchanged files
- Locate a document for reindexing or removal
- Report document and chunk statistics
- Remove only the chunks and registry entry associated with a selected document

If the JSON file is missing, empty, or corrupted, the registry recreates an
empty `{"documents": []}` registry at startup.

---

## Hybrid Retriever

### Vector Search

**Stack:** ChromaDB + `nomic-embed-text`

**Purpose:** Semantic similarity — matches concepts even when the exact words differ.

> **Example**
> *Question:* "Why should magnesium ribbon be cleaned?"
> Returns conceptually related passages, regardless of exact lexical overlap.

### BM25 Search

**Library:** [`rank-bm25`](https://github.com/dorianbrown/rank_bm25)

**Purpose:** Keyword matching — useful for:

- Class names
- Error codes
- Domain keywords
- Acronyms

### Hybrid Merge

Combines vector and BM25 results using weighted score fusion:

| Variable | Default |
|---|---|
| `RAG_VECTOR_WEIGHT` | `0.7` |
| `RAG_BM25_WEIGHT` | `0.3` |

### Deduplication

Deduplication runs **before** re-ranking, keyed on:

```
(source, page, MD5(normalized_chunk_text))
```

**Purpose:** Prevent multiple copies of the same chunk from reaching the re-ranker.

The normalized text is lowercased and has surrounding/repeated whitespace
collapsed before hashing. Document identity for ingestion and registry
management uses SHA-256 over the original file bytes.

---

## FlashRank Re-Ranking

**Purpose:** Improve the precision of the candidate set before context assembly.

**Pipeline**

```text
Hybrid Results
      │
      ▼
  FlashRank
      │
      ▼
Best Results
```

**Model:** `ms-marco-MiniLM-L-12-v2` (`FLASHRANK_MODEL`)

---

## Context Builder

**Responsibilities**

- Filter results by threshold
- Enforce top-N limits
- Assemble the final context payload

**Configuration**

| Variable | Default |
|---|---|
| `RAG_MAX_CONTEXT_CHUNKS` | `5` |
| `RAG_MIN_RERANK_SCORE` | `0.20` |

**Output:** An ordered set of `Document` objects supplied to the LLM as context.

---

## Answer Generation

Uses the OpenAI-compatible Ollama endpoint:

```python
from openai import OpenAI

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
)
```

**Model:** `llama3.1:latest` (`MODEL`)

**Supports**

- Grounded answers (context-constrained)
- General-knowledge answers
- Graceful fallback responses

### Fallback Logic

> **Scenario**
> *Question:* "Who is Sachin Tendulkar?"
> *Knowledge base:* NCERT Science
>
> **Result:** No relevant context found → the system automatically falls back to **general LLM knowledge**.

---

## Metadata Schema

Each stored chunk carries the following metadata:

```json
{
  "source": "knowledge/document.pdf",
  "file_name": "document.pdf",
  "source_file": "document.pdf",
  "page": 4,
  "chunk_id": "document.pdf_chunk_10",
  "chunk_index": 10,
  "document_hash": "SHA-256 document file digest",
  "document_type": "pdf"
}
```

**Used for**

- Source citations
- Debugging
- Traceability

---

## Configuration

Create a `.env` file at the repository root. The following variables are
recognized by the RAG modules:

```dotenv
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=llama3.1:latest
RAG_TEMPERATURE=0.2

OLLAMA_HOST=http://localhost:11434
RAG_EMBEDDING_MODEL=nomic-embed-text

RAG_DOCUMENTS_PATH=./knowledge
RAG_CHROMA_PATH=./chroma_db
RAG_COLLECTION_NAME=knowledge_base

RAG_VECTOR_TOP_K=10
RAG_BM25_TOP_K=10
RAG_VECTOR_WEIGHT=0.7
RAG_BM25_WEIGHT=0.3
RAG_MIN_HYBRID_SCORE=0.20

FLASHRANK_MODEL=ms-marco-MiniLM-L-12-v2
RAG_MAX_CONTEXT_CHUNKS=5
RAG_MIN_RERANK_SCORE=0.20

RAG_CHUNK_SIZE=600
RAG_CHUNK_OVERLAP=150

LOG_LEVEL=INFO
LOG_FILE=logs/agent.log
```

### LLM

| Variable | Value |
|---|---|
| `BASE_URL` | `http://localhost:11434/v1` |
| `API_KEY` | `ollama` |
| `MODEL` | `llama3.1:latest` |

### Embeddings

| Variable | Value |
|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` |
| `RAG_EMBEDDING_MODEL` | `nomic-embed-text` |

### Knowledge Base

| Variable | Value |
|---|---|
| `RAG_DOCUMENTS_PATH` | `./knowledge` |
| `RAG_CHROMA_PATH` | `./chroma_db` |
| `RAG_COLLECTION_NAME` | `knowledge_base` |

### Retrieval

| Variable | Value |
|---|---|
| `RAG_VECTOR_TOP_K` | `10` |
| `RAG_BM25_TOP_K` | `10` |
| `RAG_VECTOR_WEIGHT` | `0.7` |
| `RAG_BM25_WEIGHT` | `0.3` |
| `RAG_MIN_HYBRID_SCORE` | `0.20` |

### Re-Ranking

| Variable | Value |
|---|---|
| `FLASHRANK_MODEL` | `ms-marco-MiniLM-L-12-v2` |
| `RAG_MIN_RERANK_SCORE` | `0.20` |

### Chunking

| Variable | Value |
|---|---|
| `RAG_CHUNK_SIZE` | `1000` code default; `.env` example uses `600` |
| `RAG_CHUNK_OVERLAP` | `200` code default; `.env` example uses `150` |

### Logging

| Variable | Default |
|---|---|
| `LOG_LEVEL` | `INFO` |
| `LOG_FILE` | `logs/agent.log` |

Application modules use a shared logging setup so ingestion, retrieval,
generation, and UI operations write consistently to the configured log file.

---

## Installation and First Run

Complete setup instructions are in [SETUP.md](./SETUP.md). The minimum local
workflow is:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

ollama pull llama3.1:latest
ollama pull nomic-embed-text

mkdir knowledge
streamlit run rag_ui.py
```

Place PDF files in `knowledge/` before starting. The Streamlit workbench can also
upload PDF files and index them directly.

---

## Running the RAG Standalone

### Console Mode

```bash
python -m rag.test_rag
```

**Features**

- Ask questions interactively
- View source citations
- Inspect retrieval scores

### Streamlit Workbench

```bash
streamlit run rag_ui.py
```

**Features**

- Upload PDFs
- Ask questions
- View retrieval steps
- Inspect sources
- Debug retrieval

---

## Adding New Documents

### Method 1 — Filesystem Drop

1. Copy PDFs into the `knowledge/` directory:

   ```text
   knowledge/
   ├── SpringBoot.pdf
   ├── Java17.pdf
   └── Microservices.pdf
   ```

2. Reload the knowledge base:

   ```python
   rag.reload()
   ```

### Method 2 — Streamlit Upload

```text
Upload PDF
     │
     ▼
Save to knowledge/
     │
     ▼
Reload KB
```

---

## Integration with the Main Application

### Application Flow

```text
User Question
      │
      ▼
RAG Retrieval
      │
      ▼
MCP Tool Check
      │
      ▼
LLM
      │
      ▼
Final Response
```

### Current Integration

Retrieve context and sources:

```python
context, sources = rag.retrieve_context(question)
```

Inject the context into the message list **before** the final LLM call:

```python
send_messages.append(context)
```

---

## Troubleshooting

### Embedding Error

**Symptom**

```text
/v1/api/embed
404
```

**Cause:** Incorrect Ollama base URL.

**Fix**

```env
OLLAMA_HOST=http://localhost:11434
```

---

### No Relevant Context Found

**Cause:** The question is not covered by the knowledge base.

**Result:** The system enters **General Knowledge Mode** and answers from the LLM's pretrained knowledge.

---

### Low Quality Answers

1. Open the **Retrieval Debug** panel in `rag_ui.py`.
2. Inspect for:
   - Wrong chunks retrieved
   - Missing chunks
   - Low re-rank scores

---

## 📊 Diagram 1 — System Context (C4 Level 1)
Shows who uses the system and which external services it depends on.

![](/asserts/C4%20Level%201.png)

## 📊 Diagram 2 — Container / Component Diagram (Master View)
The complete internal structure of the RAG package and its external dependencies.

![](/asserts/Master-View.png)

## 📊 Diagram 3 — Query Sequence (End‑to‑End)
The exact runtime ordering of a single user query — ideal for onboarding and debugging.

![](/asserts/Query-Sequence-End‑to‑End.png)

## 📊 Diagram 4 — Ingestion Pipeline
How a PDF becomes searchable chunks in ChromaDB.
![](/asserts/Ingestion-Pipeline.png)

## 📊 Diagram 5 — Hybrid Retriever Internals
The algorithm inside retriever.py + reranker.py + context_builder.py.

![](/asserts/Hybrid-Retriever-Internals.png)

## 📊 Diagram 6 — Integration with the Main Application
How the RAG service plugs into the Agent UI (including MCP tool check).

![](/asserts/Integration-with-the-Main-Application.png)

## 📊 Diagram 7 — Deployment View
What runs where on the developer / user machine.

![](/asserts/Deployment-View.png)


---


flowchart LR
    subgraph HOST["Local Machine"]
        UI["Agent UI / Streamlit"]
        RAGP["RAG Package"]
        PDF["knowledge/"]
        DB[("chroma_db/")]
        ENV[".env"]
        LLM["Chat Model llama3.1"]
        EMB["Embed Model nomic-embed-text"]
    end
    UI --> RAGP
    RAGP --> PDF
    RAGP --> DB
    RAGP -->|HTTP :11434| LLM
    RAGP -->|HTTP :11434| EMB
    ENV -.-> RAGP
