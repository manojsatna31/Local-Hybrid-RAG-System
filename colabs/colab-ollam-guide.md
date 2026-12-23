# Run Ollama on Google Colab

Use the notebooks in this folder to run Ollama on a **free Colab GPU** and expose it through a Cloudflare Quick Tunnel, so the RAG app or VS Code Copilot on your machine can use it as if it were local.

```text
Your machine (RAG app / VS Code) ──HTTPS──► https://<random>.trycloudflare.com
                                                    │  Cloudflare Tunnel
                                              Colab runtime: Ollama on localhost:11434 (GPU)
```

---

## Pick your notebook

Three notebooks are available — each tuned for a different workload. **They are not interchangeable** — pick the one that matches what you're doing.

| Notebook | Use it for | Models | Context | Tool calling |
|---|---|---|---|---|
| **[`colab-ollam.ipynb`](./colab-ollam.ipynb)** | The RAG app in this repo | `nomic-embed-text`, `llama3.1`, `phi4-mini` | 8k | — |
| **[`Colab_Ollama_Ask_Mode.ipynb`](./Colab_Ollama_Ask_Mode.ipynb)** | VS Code Copilot **Ask Mode** (chat Q&A) | `qwen2.5-coder:14b`, `qwen2.5-coder:7b` | 8k | ❌ |
| **[`colab-ollam-coder.ipynb`](./colab-ollam-coder.ipynb)** | VS Code Copilot **Agent Mode** (vibe coding) | `qwen2.5-coder:3b`, `qwen2.5-coder:7b` | 16k | ✅ |

**Don't know which one?**
- *Running this RAG project* → `colab-ollam.ipynb`
- *Asking Copilot to explain / write a snippet* → `Colab_Ollama_Ask_Mode.ipynb`
- *Asking Copilot to edit files and fix tests iteratively* → `colab-ollam-coder.ipynb`

---

## Common prerequisites (all notebooks)

1. Open the notebook on [Google Colab](https://colab.research.google.com) or from Google Drive.
2. **Runtime → Change runtime type → Hardware accelerator: GPU.** A free **Tesla T4 (15 GB VRAM)** is enough for every model listed above.
3. Run the first cell (`!nvidia-smi`) — you should see a GPU name, driver version, and CUDA version.

> **No GPU listed?** You're on a CPU runtime — change the runtime type and reconnect before continuing.

---

## Notebook 1 — `colab-ollam.ipynb` (RAG app)

Use this notebook when you want this repo's **RAG pipeline** to use a Colab GPU instead of your local Ollama.

### What it does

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

Ollama is started with `OLLAMA_HOST=0.0.0.0:11434`, `OLLAMA_ORIGINS=*`, and `OLLAMA_MAX_LOADED_MODELS=1` — only one model stays loaded in VRAM at a time, which prevents out-of-memory errors on a T4 when switching between the chat and embedding models.

### Run it, step by step

1. **Run Cell 1** — install + pull models (no edits needed for the default setup). Installs `zstd`, `curl`, `wget`, `ca-certificates`, Ollama, and `cloudflared`; starts `ollama serve` in the background (logs in `ollama.log`); pulls every model in `MODELS_TO_INSTALL`; verifies via `http://localhost:11434/api/tags`. This is the slowest cell — model downloads take several minutes.
2. **Run Cell 2** — waits a **5-minute cooldown** (`POST_INSTALL_DELAY_SEC = 300`, progress logged every 30 s), then starts `cloudflared tunnel --protocol http2`, extracts the `https://…trycloudflare.com` URL into `PUBLIC_URL`, waits 60 s for DNS propagation, validates `<PUBLIC_URL>/api/tags`. Copy the `PUBLIC_URL` from the final line.
3. **Edit one line in Cell 3 first**: replace the hardcoded `PUBLIC_URL="https://coastal-above-spam-speaks.trycloudflare.com"` with the URL from Cell 2 (or delete the line to reuse the variable). **Run Cell 3** — verifies `llama3.1:latest`, picks a random `TEST_QUESTIONS` prompt, and streams the answer, reporting TTFB, chunk count, and total time.
4. **Connect the RAG app** — update `.env` on your machine:

   ```dotenv
   BASE_URL=https://your-url.trycloudflare.com/v1
   OLLAMA_HOST=https://your-url.trycloudflare.com
   MODEL=llama3.1:latest
   RAG_EMBEDDING_MODEL=nomic-embed-text
   ```

   `BASE_URL` keeps the `/v1` suffix (OpenAI-compatible chat endpoint). `OLLAMA_HOST` must **not** have it (native embeddings endpoint). Then start the app as in [SETUP.md](../SETUP.md#step-6--run-the-app-pick-one).

   **Quick sanity check** from your machine before starting the app:

   ```bash
   curl https://your-url.trycloudflare.com/api/tags
   ```

   You should get JSON listing the three models.

### Customize

- **Change models:** edit `MODELS_TO_INSTALL` in Cell 1 *before* running it, using exact Ollama names with tags.
- **Change test prompts:** edit `TEST_QUESTIONS` in Cell 3.
- **Timing and retries** (defaults tuned for reliability):

| Setting | Cell | Default | Meaning |
|---|---|---|---|
| `MAX_STARTUP_ATTEMPTS` × `STARTUP_POLL_INTERVAL_SEC` | 1 | 20 × 2 s | Wait for Ollama API to come up |
| `POST_INSTALL_DELAY_SEC` | 2 | 300 s | Cooldown before starting the tunnel |
| `URL_EXTRACT_TIMEOUT_SEC` | 2 | 60 s | Wait for the `trycloudflare.com` URL in `cloudflared.log` |
| `DNS_PROPAGATION_WAIT_SEC` | 2 | 60 s | Wait before validating the public URL |
| `VALIDATION_MAX_ATTEMPTS` × `VALIDATION_RETRY_INTERVAL_SEC` | 2 | 30 × 5 s | Public `/api/tags` validation retries |
| `STREAM_MAX_ATTEMPTS` × `STREAM_RETRY_INTERVAL_SEC` | 3 | 24 × 5 s | Streaming test retries (90 s timeout each) |

---

## Notebook 2 — `Colab_Ollama_Ask_Mode.ipynb` (VS Code Ask Mode)

Use this when you want **high-quality code Q&A** inside VS Code Copilot's **Ask** panel (the chat pane, *not* Agent). Think: "explain this file", "why is my regex wrong", "write a bash one-liner".

### Why a 14B model at 8k context?

Copilot **Ask** is **single-turn** — you ask a question, it answers, done. No file edits, no command execution, no tool calls. The context is usually just your open file + the question (2–4k tokens), so you spend the VRAM budget on **model size** instead of context. A 14B model with 8k context fits comfortably in a 15 GB T4 and gives noticeably better reasoning than a 7B.

### What it does

| Cell | What it does | You are done when you see |
|---|---|---|
| **Cell 1** | `!nvidia-smi` GPU check | A GPU model (T4) |
| **Cell 2** | Install Ollama + `cloudflared`, start Ollama, pull `qwen2.5-coder:14b` and `qwen2.5-coder:7b` | `🎉 Ask-Mode setup complete` |
| **Cell 3** | Start tunnel, **pre-warm 14B into VRAM** (measures tok/s), **print a ready-to-paste VS Code JSON** | The JSON snippet in the output |

### Ollama flags set by Cell 2

| Flag | Value | Why |
|---|---|---|
| `OLLAMA_CONTEXT_LENGTH` | `8192` | Lean — leaves VRAM for the 14B model |
| `OLLAMA_FLASH_ATTENTION` | `1` | Faster attention + lower VRAM |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Halves KV cache memory bandwidth |
| `OLLAMA_NUM_PARALLEL` | `1` | 100% GPU to the single user |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | Prevents T4 OOM on model switch |
| `OLLAMA_KEEP_ALIVE` | `-1` | Pins the active model in VRAM permanently |

### Run it

1. **Cell 1** — verify GPU.
2. **Cell 2** — install, start Ollama, pull models (~5–8 minutes).
3. **Cell 3** — start tunnel, warm up 14B, print the JSON snippet.
4. **Copy the JSON** from Cell 3's output and paste it into VS Code's `chatLanguageModels.json` (`"models"` array). The JSON looks like:

   ```json
   [
     {
       "id": "qwen2.5-coder:14b",
       "name": "Qwen 2.5 Coder 14B (Ask Pro)",
       "url": "https://<your-url>.trycloudflare.com/v1",
       "toolCalling": false,
       "vision": false,
       "maxInputTokens": 6500,
       "maxOutputTokens": 1692
     },
     {
       "id": "qwen2.5-coder:7b",
       "name": "Qwen 2.5 Coder 7B (Ask Fast)",
       "url": "https://<your-url>.trycloudflare.com/v1",
       "toolCalling": false,
       "vision": false,
       "maxInputTokens": 6500,
       "maxOutputTokens": 1692
     }
   ]
   ```

5. **Reload VS Code** (`Ctrl+Shift+P` → *Developer: Reload Window*) and pick the model from the Copilot model dropdown.

### Notes

- `toolCalling: false` is **correct** for Ask Mode — don't switch to `true` unless you move to Agent Mode.
- `maxInputTokens: 6500` + `maxOutputTokens: 1692` = 8192 = `OLLAMA_CONTEXT_LENGTH` — leave this alone unless you also bump the context flag.
- Cell 3's **warmup prompt** is what pins the 14B model in VRAM. If you skip it, the first real question will stall 30–90 s.

---

## Notebook 3 — `colab-ollam-coder.ipynb` (VS Code Agent / Vibe Coding)

Use this when you want **VS Code Copilot Agent Mode** to iterate on your code — read files, propose edits, run tests, observe failures, fix them. Multi-turn loops, tool calls, and larger context all matter here.

### Why a 3B model at 16k context?

Copilot **Agent** loops: read file → propose edit → apply → run command → observe → repeat. Each loop adds to context (tool results, diffs, terminal output). 8k is too tight — 16k is comfortable. And **3B is ~2.5× faster per token than 7B on a T4** — that speed compounds when the agent is making 10–15 model calls per task. Use 7B only when you're stuck on a hard bug.

### What it does

| Cell | What it does | You are done when you see |
|---|---|---|
| **Cell 1** | `!nvidia-smi` GPU check | A GPU model (T4) |
| **Cell 2** | Install Ollama + `cloudflared`, start Ollama, pull `qwen2.5-coder:3b` and `qwen2.5-coder:7b` | `🎉 Setup complete` |
| **Cell 3** *(markdown)* | Reference VS Code JSON + JS keep-alive snippet | Copy from the cell |

### Ollama flags set by Cell 2

| Flag | Value | Why |
|---|---|---|
| `OLLAMA_CONTEXT_LENGTH` | `16384` | Larger — agent loops accumulate context |
| `OLLAMA_FLASH_ATTENTION` | `1` | Faster prefill |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Halves KV cache memory |
| `OLLAMA_NUM_PARALLEL` | `1` | 100% GPU to single agent stream |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | Prevents T4 OOM on switch |
| `OLLAMA_KEEP_ALIVE` | `-1` | Pins the active model in VRAM |

### ⚠️ One gap you must fill

This notebook **does not start the Cloudflare tunnel** — there's no `cloudflared tunnel --url localhost:11434` cell in the code. The markdown JSON has a placeholder `"url": "https://trycloudflare.com"`. **Until you add a tunnel cell, VS Code cannot reach Colab.**

**Quick fix** — add this as a new code cell after Cell 2 (it's essentially Cell 3 from the Ask Mode notebook minus the JSON print):

```python
import re, subprocess, time
from pathlib import Path

LOCAL_URL = "http://localhost:11434"
CF_LOG = "cloudflared.log"

subprocess.run(["pkill", "-f", "cloudflared"], capture_output=True)
time.sleep(1)

logf = open(CF_LOG, "w", encoding="utf-8")
subprocess.Popen(
    ["cloudflared", "tunnel", "--protocol", "http2", "--url", LOCAL_URL],
    stdout=logf, stderr=subprocess.STDOUT, text=True,
)

PUBLIC_URL = None
t0 = time.monotonic()
while time.monotonic() - t0 < 60:
    logf.flush()
    m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
                  Path(CF_LOG).read_text(errors="replace"))
    if m:
        PUBLIC_URL = m.group(0)
        break
    time.sleep(1)

assert PUBLIC_URL, "Tunnel URL not found — see cloudflared.log"
print(f"\n✅ PUBLIC_URL = {PUBLIC_URL}")
print(f"\nPaste this into VS Code chatLanguageModels.json as the model's \"url\": \"{PUBLIC_URL}/v1\"")
```

### Run it

1. **Cell 1** — verify GPU.
2. **Cell 2** — install, start Ollama, pull models.
3. **Paste the tunnel cell above** as Cell 3 and run it — copy the printed `PUBLIC_URL`.
4. **Copy the VS Code JSON** from the markdown cell and replace `https://trycloudflare.com` with `https://<PUBLIC_URL without https://>`+`/v1` — i.e. `"url": "https://<random>.trycloudflare.com/v1"`.
5. **Optional — install the keep-alive script.** Free Colab runtimes suspend when idle. The markdown cell has a JS snippet that opens a silent `AudioContext` and pings the Connect button every 60 s. Open the Colab tab → DevTools Console (`F12` → Console; type `allow pasting` first in Chrome) → paste the snippet → press Enter. You'll see `✅ Colab Keep-Alive active!`.
6. **Reload VS Code** and pick a model from the Copilot dropdown.

### Notes

- `toolCalling: true` is **required** for Agent Mode — don't set it to `false` or the agent cannot call tools.
- `maxInputTokens: 14000` + `maxOutputTokens: 2048` = 16048 ≈ 16k — matches `OLLAMA_CONTEXT_LENGTH`.
- The **keep-alive JS** only exists in this notebook. Add it to your Ask Mode workflow too if Colab keeps disconnecting mid-session.

---

## Ask Mode vs Agent Mode — quick comparison

| | Ask Mode notebook | Coder/Agent notebook |
|---|---|---|
| **Primary model** | `qwen2.5-coder:14b` | `qwen2.5-coder:3b` |
| **Context window** | 8,192 | 16,384 |
| **Tokens/sec on T4** | ~12–20 (est.) | ~60–90 |
| **Tool calling** | ❌ `false` | ✅ `true` |
| **Best for** | "Explain this file", "Why is this failing", "Draft a test" | "Refactor this class", "Fix the failing test", "Add feature X end-to-end" |
| **Typical query time** | 5–20 s | 1–5 s per turn |
| **Multi-turn loops** | No | Yes (5–15 turns typical) |
| **VRAM fit (T4 15 GB)** | 14B × 8k = tight but OK | 3B × 16k = very comfortable |

> **Rule of thumb:** Ask Mode = *quality per answer*. Agent Mode = *quality per minute*. Pick the notebook that matches your intent — don't cross-wire them (a 14B model in Agent Mode will stall; a 3B model in Ask Mode will underwhelm on hard questions).

---

## Troubleshooting

The notebook prints the relevant log tail automatically on failure. For manual checks in a new cell: `print(tail_file("ollama.log", 50))` or `print(tail_file("cloudflared.log", 50))`.

| Symptom | Likely cause | Fix |
|---|---|---|
| `nvidia-smi` shows no GPU | CPU runtime selected | Runtime → Change runtime type → GPU, reconnect, re-run from the top |
| Cell 2: pre-flight helper/`LOCAL_URL` missing | Cell 1 not run in this runtime | Run Cell 1 first |
| Cell 1: Ollama did not respond | Server crashed or port busy | Read the `ollama.log` tail in the error; restart runtime and re-run Cell 1 |
| Cell 2: no `trycloudflare` URL within 60 s | Tunnel failed to start | Check `cloudflared.log`; re-run Cell 2 (it kills prior `cloudflared` processes first) |
| Cell 3: pre-flight cannot reach `PUBLIC_URL` | Hardcoded stale URL (Ask Mode), or tunnel/runtime died | Paste the current Cell 2 URL into Cell 3; if the runtime restarted, re-run Cells 1–2 for a new URL |
| Cell 3: model not found | `TARGET_MODEL` not in `MODELS_TO_INSTALL` | Match the exact name from `/api/tags`, or add it in Cell 1 and re-run |
| **Agent notebook: VS Code says "connection refused"** | The coder notebook has no tunnel cell — you added one, but maybe it wasn't run | Run the tunnel cell (see §*One gap you must fill*) and confirm `PUBLIC_URL` is printed |
| **Agent notebook: Copilot refuses tool calls** | `toolCalling: false` or wrong model | Confirm the JSON has `"toolCalling": true` for the 3b/7b entries |
| **Ask notebook: first question hangs 60 s** | Warmup skipped | Re-run Cell 3 to pre-load the 14B into VRAM |
| **`git status` shows junk files** | `.env` was overwritten with the public URL | Revert `.env` to `localhost:11434` before committing |
| Worked, then stopped | Colab recycled/disconnected the runtime | Re-run Cells 1–2 (or 1–3), copy the **new** `PUBLIC_URL`, update `.env` / VS Code JSON |

---

## Know the limits

- **The URL is temporary.** It changes every time the tunnel restarts, and dies with the Colab runtime. Updating `.env` (RAG) or `chatLanguageModels.json` (VS Code) is part of every new session.
- **Nothing persists.** Downloaded models are gone after a runtime reset; Cell 1 re-pulls them.
- **The tunnel is public and unauthenticated.** Anyone with the URL can call your Ollama. Do not share it, and do not send passwords, API keys, or private documents through it. `OLLAMA_ORIGINS=*` also allows browser-origin calls.
- **Session limits apply.** Free Colab runtimes disconnect when idle and have usage caps — this setup is for development and demos, not production serving.
- **Don't commit the tunnel URL.** `.env` and `chatLanguageModels.json` should stay local. If you keep them in Git, add them to `.gitignore` first.

---

## Ollama models — performance comparison (NVIDIA T4)

| Model | VRAM | Speed | Tool calling | Best use case |
|---|---|---|---|---|
| `qwen2.5-coder:3b` ⭐ | ~2.5 GB | 60–90+ tok/s | ✅ reliable | Best speed, coding, and AI agents |
| `qwen2.5-coder:7b-instruct-q4_K_M` | ~4.7 GB | ~2.5× slower than 3B | ✅ supported | Complex coding and reasoning |
| `qwen2.5-coder:14b` | ~9–10 GB | ~12–20 tok/s | ✅ supported | Ask-mode Q&A, high quality |
| `qwen3:8b` / `qwen3-coder` | quant-dependent | moderate | ✅ supported | Advanced coding and agent workflows |
| `qwen3:4b` | ~3 GB* | very fast | ✅ supported | Fast JSON and tool calling |
| `llama3.2:3b` | ~2 GB* | very fast | ✅ supported | Lightweight agents and JSON generation |

### Recommendations

| Priority | Recommended model | Which notebook |
|---|---|---|
| 🚀 Fastest coding | `qwen2.5-coder:3b` | Coder |
| 🤖 Best for AI agents | `qwen2.5-coder:3b` | Coder |
| 💻 Complex code editing | `qwen2.5-coder:7b-instruct-q4_K_M` | Coder / Ask |
| 🎯 Best Ask-mode quality | `qwen2.5-coder:14b` | Ask Mode |
| ⚡ Fast JSON tool calling | `qwen3:4b` / `llama3.2:3b` | Coder |

### Important notes

- **Quantization:** prefer `q4_K_M` over fp16 or `q8_0` for lower VRAM.
- **Model size:** `qwen2.5-coder:3b` downloads ~1.9 GB.
- **GPU memory:** actual VRAM depends on model size, quantization, and context length.
- **Performance:** `qwen2.5-coder:3b` runs ~2.5× faster than the 7B variant on a T4.

### Final recommendation

⭐ **`qwen2.5-coder:3b`** — best balance of fast inference, low VRAM, coding capability, and tool-call support. Use 14B in Ask Mode when *quality per answer* matters more than *speed per turn*.