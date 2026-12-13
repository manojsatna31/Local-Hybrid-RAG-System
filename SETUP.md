## Requirements

- Python 3.10 or later
- Ollama
- A chat model, such as `llama3.1:latest`
- The `nomic-embed-text` embedding model
- `pip` and a Python virtual environment

## Installation

### 1. Install Ollama

Download Ollama from https://ollama.com/download.

Verify the installation:

```bash
ollama --version
```

Pull the chat and embedding models:

```bash
ollama pull llama3.1:latest
ollama pull nomic-embed-text
ollama list
```

### 2. Create the Python Environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Upgrade `pip` and install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
pip freeze > requirements.txt
```

### 3. Configure the Environment

Create or update `.env`:

```dotenv
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=llama3.1:latest
RAG_DOCUMENTS_PATH=./knowledge
RAG_CHROMA_PATH=./chroma_db
RAG_COLLECTION_NAME=knowledge_base
OLLAMA_HOST=http://localhost:11434
RAG_EMBEDDING_MODEL=nomic-embed-text

LOG_LEVEL=INFO
LOG_FILE=logs/agent.log
LOG_SUPPRESS=watchfiles,httpx,httpcore,uvicorn.access
```
## Knowledge Database Setup

Create a `knowledge` directory and place PDF files inside it:

```text
knowledge/
├── product-guide.pdf
├── policy.pdf
└── training-material.pdf
```


streamlit run rag_ui.py
