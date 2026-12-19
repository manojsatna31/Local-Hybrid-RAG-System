# Run Ollama on Google Colab

Use the [`colab-ollam.ipynb`](./colab-ollam.ipynb) notebook to run Ollama on a free Colab GPU and expose it through a Cloudflare Quick Tunnel, so the RAG app on your machine can use it as if it were local.

```text
Your machine (RAG app) ──HTTPS──► https://<random>.trycloudflare.com
                                        │  Cloudflare Tunnel
                                  Colab runtime: Ollama on localhost:11434 (GPU)
```

## The notebook at a glance

The notebook has **4 code cells**, run top to bottom. Cells 1–3 are numbered inside the code; the first cell is just the GPU check.

| Cell | What it does | You are done when you see |
|---|---|---|
| **GPU check** | Runs `!nvidia-smi` | A GPU model (e.g. T4) with driver/CUDA versions |
| **Cell 1** — Setup | Steps 1–3: install Ollama + `cloudflared`, start Ollama, pull and verify models | `🎉 ALL INSTALLATION STEPS COMPLETE` + installed model summary |
| **Cell 2** — Tunnel | Pre-flight check → **5-minute cooldown** → Step 4: start tunnel, extract `PUBLIC_URL` → Step 5: validate it | `Step 5 complete: Public tunnel live at https://…trycloudflare.com` |
| **Cell 3** — Test | Pre-flight check → Step 6: streaming `/api/generate` test against `llama3.1:latest` | Streamed answer + `🎉 ALL VALIDATION STEPS COMPLETE` |

Default models pulled by Cell 1 (`MODELS_TO_INSTALL`):

```python
MODELS_TO_INSTALL = [
    "nomic-embed-text:latest",   # embeddings for the RAG app
    "llama3.1:latest",           # chat model, also the Cell 3 test model
    # "gemma4:latest",           # optional, uncomment to enable
    "phi4-mini:latest",
]
```

Ollama is started with `OLLAMA_HOST=0.0.0.0:11434`, `OLLAMA_ORIGINS=*`, and `OLLAMA_MAX_LOADED_MODELS=1` — only one model stays loaded in VRAM at a time, which prevents out-of-memory errors on a T4 (15 GB) when switching between the chat and embedding models.

## Run it, step by step

### 1. Open the notebook with a GPU runtime

1. Upload `colab-ollam.ipynb` to [Google Colab](https://colab.research.google.com), or open it from Google Drive.
2. **Runtime → Change runtime type → Hardware accelerator: GPU** (T4 is enough for the default models).
3. Run the first cell (`!nvidia-smi`).

[Colab Ollama](../asserts/colab-ollama.png)

No GPU shown? You are on a CPU runtime — change the runtime type and reconnect before continuing.

### 2. Run Cell 1 — install and pull models

Just run it; no edits needed for the default setup. It installs system packages (`zstd`, `curl`, `wget`, `ca-certificates`), Ollama, and `cloudflared`, starts `ollama serve` in the background (logs in `ollama.log`), pulls every model in `MODELS_TO_INSTALL`, and verifies them via `http://localhost:11434/api/tags`.

This is the slowest cell — model downloads take several minutes. Wait for `ALL INSTALLATION STEPS COMPLETE` and check the model summary lists all three models with their sizes.

### 3. Run Cell 2 — create the public URL

Run it and wait. By design it first waits a **5-minute cooldown** (`POST_INSTALL_DELAY_SEC = 300`, progress logged every 30 s), then starts `cloudflared tunnel --protocol http2`, extracts the `https://…trycloudflare.com` URL into `PUBLIC_URL`, waits 60 s for DNS propagation, and validates `<PUBLIC_URL>/api/tags` with retries.

Copy the `PUBLIC_URL` from the final line — you need it in the next two steps. Cell 2 depends on Cell 1's helpers and running Ollama process, so never run it first or after a runtime restart without re-running Cell 1.

### 4. Run Cell 3 — test streaming generation

> ⚠️ **Edit one line first.** Cell 3 currently hardcodes an old tunnel URL:
>
> ```python
> PUBLIC_URL="https://coastal-above-spam-speaks.trycloudflare.com"
> ```
>
> Replace it with the `PUBLIC_URL` you just copied from Cell 2 — or delete the line entirely to reuse Cell 2's variable in the same runtime. If you skip this, Cell 3 tests a dead URL and fails its pre-flight check.

Then run Cell 3. It verifies `llama3.1:latest` exists at `<PUBLIC_URL>/api/tags`, picks a random question from `TEST_QUESTIONS`, and streams the answer from `/api/generate`, reporting time-to-first-token (TTFB), chunk count, and total time.

### 5. Connect the RAG app

In the project's `.env` on your machine, point both Ollama settings at the tunnel URL:

```dotenv
BASE_URL=https://your-url.trycloudflare.com/v1
OLLAMA_HOST=https://your-url.trycloudflare.com
MODEL=llama3.1:latest
RAG_EMBEDDING_MODEL=nomic-embed-text
```

`BASE_URL` keeps the `/v1` suffix (OpenAI-compatible chat endpoint); `OLLAMA_HOST` must **not** have it (native embeddings endpoint). Then start the app as in [SETUP.md](../SETUP.md#step-6--run-the-app-pick-one). Do not use `localhost:11434` in `.env` — on your machine that means your machine, not Colab.

Quick sanity check from your machine before starting the app:

```bash
curl https://your-url.trycloudflare.com/api/tags
```

You should get JSON listing the three models.

## Customize

**Change models:** edit `MODELS_TO_INSTALL` in Cell 1 *before* running it, using exact Ollama names with tags. To test a different model in Cell 3, also set `TARGET_MODEL` there (it must be one of the pulled models). Uncomment `"gemma4:latest"` to add Gemma. Keep total size reasonable for T4 disk/VRAM — one model loaded at a time helps, but every pulled model still uses disk.

**Change test prompts:** edit `TEST_QUESTIONS` in Cell 3; one is chosen at random per run.

**Timing and retries** (defaults are tuned for reliability; shorten only for testing):

| Setting | Cell | Default | Meaning |
|---|---|---|---|
| `MAX_STARTUP_ATTEMPTS` × `STARTUP_POLL_INTERVAL_SEC` | 1 | 20 × 2 s | Wait for Ollama API to come up |
| `POST_INSTALL_DELAY_SEC` | 2 | 300 s | Cooldown before starting the tunnel |
| `URL_EXTRACT_TIMEOUT_SEC` | 2 | 60 s | Wait for the `trycloudflare.com` URL in `cloudflared.log` |
| `DNS_PROPAGATION_WAIT_SEC` | 2 | 60 s | Wait before validating the public URL |
| `VALIDATION_MAX_ATTEMPTS` × `VALIDATION_RETRY_INTERVAL_SEC` | 2 | 30 × 5 s | Public `/api/tags` validation retries |
| `STREAM_MAX_ATTEMPTS` × `STREAM_RETRY_INTERVAL_SEC` | 3 | 24 × 5 s | Streaming test retries (90 s timeout each) |

## Troubleshooting

The notebook prints the relevant log tail automatically on failure. For manual checks in a new cell: `print(tail_file("ollama.log", 50))` or `print(tail_file("cloudflared.log", 50))`.

| Symptom | Likely cause | Fix |
|---|---|---|
| `nvidia-smi` shows no GPU | CPU runtime selected | Runtime → Change runtime type → GPU, reconnect, re-run from the top |
| Cell 2: pre-flight helper/`LOCAL_URL` missing | Cell 1 not run in this runtime | Run Cell 1 first |
| Cell 1: Ollama did not respond | Server crashed or port busy | Read the `ollama.log` tail in the error; restart runtime and re-run Cell 1 |
| Cell 2: no `trycloudflare` URL within 60 s | Tunnel failed to start | Check `cloudflared.log`; re-run Cell 2 (it kills prior `cloudflared` processes first) |
| Cell 3: pre-flight cannot reach `PUBLIC_URL` | Hardcoded stale URL (see Step 4), or tunnel/runtime died | Paste the current Cell 2 URL into Cell 3; if the runtime restarted, re-run Cells 1–2 for a new URL |
| Cell 3: model not found | `TARGET_MODEL` not in `MODELS_TO_INSTALL` | Match the exact name from `/api/tags`, or add it in Cell 1 and re-run |
| Worked, then stopped | Colab recycled/disconnected the runtime | Re-run Cells 1–2, copy the **new** `PUBLIC_URL`, update Cell 3 and `.env` |

## Know the limits

- **The URL is temporary.** It changes every time the tunnel restarts, and dies with the Colab runtime. Updating `.env` is part of every new session.
- **Nothing persists.** Downloaded models are gone after a runtime reset; Cell 1 re-pulls them.
- **The tunnel is public and unauthenticated.** Anyone with the URL can call your Ollama. Do not share it, and do not send passwords, API keys, or private documents through it. `OLLAMA_ORIGINS=*` also allows browser-origin calls.
- **Session limits apply.** Free Colab runtimes disconnect when idle and have usage caps — this setup is for development and demos, not production serving.
