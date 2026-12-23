# Setup

Install and run the Local Hybrid RAG System in about 10 minutes, plus model download time. Follow the steps in order and run each **Verify** check before moving on.

> **Two ways to run Ollama:** locally (Steps 1–6 below), or on a free Google Colab GPU if your machine is slow — do the [Colab guide](./colabs/colab-ollam-guide.md) first, then continue from Step 2 and use the Colab URL in Step 4.

## Before you start

- [ ] **Python 3.10+** (3.11 or 3.12 recommended) — check with `python --version`
- [ ] **This project** downloaded/cloned, and a terminal open in the project root (the folder containing `requirements.txt`)
- [ ] **Disk space** for two models: `llama3.1:latest` (~4.7 GB) and `nomic-embed-text` (~274 MB)
- [ ] **At least one PDF** to ask questions about

---

## Step 1 — Install Ollama and pull the models

1. Download and install Ollama from <https://ollama.com/download>.
2. Make sure it is running (the Ollama app starts it automatically; otherwise run `ollama serve` in a terminal and leave it open).
3. Pull the chat model and the embedding model:

```bash
ollama pull llama3.1:latest
ollama pull nomic-embed-text
```

**Verify** — both models are listed:

```bash
ollama --version
ollama list
curl http://localhost:11434/api/tags
```

If `curl` fails, Ollama is not running yet. Start it before continuing; nothing else will work without it.

## Step 2 — Create the Python environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Verify** — your prompt now starts with `(.venv)`.

> Every time you open a new terminal to run this project, activate `.venv` again first.

## Step 3 — Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Verify:**

```bash
python -c "import fastapi, streamlit, langchain_chroma, flashrank; print('Dependencies OK')"
```

> Do not run `pip freeze > requirements.txt` — it would overwrite the project's pinned dependencies with machine-specific packages.

## Step 4 — Configure `.env`

The `.env.example` file is a complete template containing every environment
setting used by the project. Copy it to `.env` before starting the application:

```powershell
# Windows PowerShell
Copy-Item -Path .env.example -Destination .env
```

```bash
# macOS / Linux
cp .env.example .env
```

To replace an existing `.env` and restore every entry to the example defaults,
use the appropriate command:

```powershell
# Windows PowerShell
Copy-Item -Path .env.example -Destination .env -Force
```

```bash
# macOS / Linux
cp -f .env.example .env
```

> The copy commands preserve all section headings and comments. Open `.env`
> and edit only the values you need to change. Never commit `.env`; it may
> contain private URLs or API keys.

To verify that `.env` was created with the desired entries:

```powershell
Get-Content .env
```

```bash
cat .env
```

**Running Ollama locally?** Keep the defaults — nothing to edit. **Running Ollama on Colab?** Change only these two lines, using the `PUBLIC_URL` from Cell 2 of the notebook:

```dotenv
BASE_URL=https://your-url.trycloudflare.com/v1
OLLAMA_HOST=https://your-url.trycloudflare.com
```

Note the difference: `BASE_URL` ends with `/v1`, `OLLAMA_HOST` does not. Mixing these up is the most common setup error (see Troubleshooting).

<details>
<summary><b>Full <code>.env</code> reference</b> (only needed if you want to tune behaviour)</summary>

```dotenv
# LLM (OpenAI-compatible endpoint)
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=llama3.1:latest
RAG_TEMPERATURE=0.2

# Embeddings (native Ollama endpoint, no /v1)
OLLAMA_HOST=http://localhost:11434
RAG_EMBEDDING_MODEL=nomic-embed-text

# Knowledge base
RAG_DOCUMENTS_PATH=./knowledge
RAG_CHROMA_PATH=./chroma_db
RAG_COLLECTION_NAME=knowledge_base

# Hybrid retrieval
RAG_VECTOR_TOP_K=10
RAG_BM25_TOP_K=10
RAG_VECTOR_WEIGHT=0.85
RAG_BM25_WEIGHT=0.15
RAG_MIN_HYBRID_SCORE=0.20

# Re-ranking and context
FLASHRANK_MODEL=ms-marco-MiniLM-L-12-v2
RAG_MAX_CONTEXT_CHUNKS=5
RAG_MIN_RERANK_SCORE=0.20

# Chunking (code defaults 1000/200; this project uses 600/150)
RAG_CHUNK_SIZE=600
RAG_CHUNK_OVERLAP=150

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/agent.log
LOG_SUPPRESS=watchfiles,httpx,httpcore,uvicorn.access
```

Changing `RAG_EMBEDDING_MODEL`, `RAG_CHUNK_SIZE`, or `RAG_CHUNK_OVERLAP` only takes effect after rebuilding the knowledge base (see below).

</details>

## Step 5 — Add your PDFs

Put PDF files in the `knowledge/` folder (create it if it does not exist):

```text
knowledge/
├── product-guide.pdf
└── policy.pdf
```

They are indexed automatically the first time the app starts. You can also upload PDFs later from either UI.

## Step 6 — Run the app (pick one)

| Interface | Command | Then open |
|---|---|---|
| **Web UI + API** (recommended) | `python rag_fastapi.py` | <http://127.0.0.1:8000> |
| **Streamlit workbench** (retrieval debugging) | `streamlit run rag_ui.py` | URL printed in terminal, usually <http://localhost:8501> |
| **Console test** | `python -m rag.test_rag` | Type a question; `q` to exit |

**Verify it works:**

1. The document list shows your PDF(s) as indexed, with a chunk count above zero.
2. Ask a question whose answer is in the PDF — the answer should cite the source document/page.
3. Ask something unrelated — it should answer from general knowledge instead of inventing a citation.

First startup is slower: it embeds every chunk and may download the FlashRank model. Later startups reuse `chroma_db/`.

**Stop the app:** press `Ctrl+C` in its terminal. Ollama can keep running in the background.

---

## Everyday tasks

**Add more PDFs:** copy them into `knowledge/` and reload from the UI, or upload through the UI. Unchanged files are skipped automatically (SHA-256 registry).

**Rebuild the knowledge base from scratch** (after changing embedding model or chunk settings): use the reload/rebuild action in the UI, or:

```python
from rag.rag_service import RAGService
rag = RAGService()
rag.reload()
print(rag.status())
```

Deleting `chroma_db/` while the app is stopped also forces a fresh index on next start.

**Use a different chat model:** `ollama pull <model>`, then set `MODEL=<model>` in `.env` and restart the app.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `curl http://localhost:11434/api/tags` fails | Ollama not running | Start the Ollama app, or run `ollama serve` |
| Embedding error, `/v1/api/embed` → `404` | `OLLAMA_HOST` wrongly includes `/v1` | Set `OLLAMA_HOST=http://localhost:11434` (no `/v1`); only `BASE_URL` has `/v1` |
| Model not found | Model not pulled, or name mismatch | `ollama list`, then `ollama pull` the exact name in `MODEL` / `RAG_EMBEDDING_MODEL` |
| `ModuleNotFoundError` | `.venv` not activated, or Step 3 skipped | Activate `.venv`, re-run `python -m pip install -r requirements.txt` |
| No relevant context found | Question not covered by your PDFs | Expected behaviour — the system answers from general knowledge. Check the PDF is indexed if it should have matched |
| Answers cite the wrong passages | Retrieval tuning | Open the Streamlit workbench, inspect retrieved chunks and re-rank scores; adjust `RAG_MIN_RERANK_SCORE` / weights in `.env`, or rebuild with different chunk size |
| Colab URL stopped working | Colab runtime recycled; tunnel URL changed | Re-run the notebook and update `BASE_URL` / `OLLAMA_HOST` with the new `PUBLIC_URL` — see the [Colab guide](./colabs/colab-ollam-guide.md) |
| Port 8000 already in use | Another app (or a previous run) is using it | Stop the other process, or close the earlier terminal |

Still stuck? Check `logs/agent.log` — ingestion, retrieval, and generation all log there.

## Stop the Application

Press `Ctrl+C` in the terminal running Streamlit or FastAPI. Ollama can remain
running in the background. To stop it, use the Ollama application or stop the
Ollama process with the appropriate operating-system command.

[**You can use the Google colab to run the project**](./colabs/colab-ollam-guide.md) 
