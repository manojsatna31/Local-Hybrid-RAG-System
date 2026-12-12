## Requirements

- Python 3.10 or later
- Ollama
- A chat model, such as `gemma4:e4b`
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
ollama pull gemma4:e4b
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
MODEL=gemma4:e4b
DATA_PATH=knowledge
CHROMA_PATH=chroma_db

LOG_LEVEL=INFO
LOG_FILE=logs/agent.log
LOG_SUPPRESS=watchfiles,httpx,httpcore,uvicorn.access
``
## Knowledge Database Setup

Create a `knowledge` directory and place PDF files inside it:

```text
knowledge/
├── product-guide.pdf
├── policy.pdf
└── training-material.pdf
```
