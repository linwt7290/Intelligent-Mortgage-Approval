# Install

You need two things: Python (3.10 or newer) and Ollama with the two models.
The kit uses only the Python standard library, so there is no `pip install`.

## 1 · Python

Check the version:

```bash
python --version        # Windows
python3 --version       # macOS / Linux
```

If it is older than 3.10, install a newer one from python.org.

## 2 · Ollama

Download and install Ollama from <https://ollama.com/download>. On Windows and
macOS the installer starts it for you; after a reboot, start Ollama from the
Start menu or the Applications folder.

Pull the two models once. They are a 1.4 GB chat model and a 639 MB embedding
model:

```bash
ollama pull qwen3:1.7b
ollama pull qwen3-embedding:0.6b
ollama list
```

`ollama list` must show both names exactly. If the chat model is listed as
`qwen3:1.7b-q4_K_M` that is fine; use the name `ollama list` prints in the
`LLM_MODEL` variable below.

## 3 · Point the kit at the models

Ollama serves an OpenAI-compatible API on `http://localhost:11434/v1`. The kit
reads four environment variables. The defaults already match a local Ollama,
so on most machines you can skip this step.

**Windows, PowerShell (current window):**

```powershell
$env:LLM_BASE_URL   = "http://localhost:11434/v1"
$env:LLM_MODEL      = "qwen3:1.7b"
$env:EMBED_BASE_URL = "http://localhost:11434/v1"
$env:EMBED_MODEL    = "qwen3-embedding:0.6b"
```

**Windows, Command Prompt:**

```bat
set LLM_BASE_URL=http://localhost:11434/v1
set LLM_MODEL=qwen3:1.7b
set EMBED_BASE_URL=http://localhost:11434/v1
set EMBED_MODEL=qwen3-embedding:0.6b
```

**macOS / Linux (bash or zsh):**

```bash
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=qwen3:1.7b
export EMBED_BASE_URL=http://localhost:11434/v1
export EMBED_MODEL=qwen3-embedding:0.6b
```

The grading machine sets the same four names, with its own values. Never
hard-code a URL in your code: read the environment.

## 4 · Check the endpoints

Chat:

```bash
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3:1.7b","messages":[{"role":"user","content":"Say OK /no_think"}],"stream":false}'
```

You should get JSON with a `choices` array. Embeddings:

```bash
curl http://localhost:11434/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-embedding:0.6b","input":["hello"]}'
```

You should get a `data` array with one `embedding` of 1024 numbers.

## 5 · Run the kit

From the folder holding this file:

```bash
python test_rag.py
python check.py
python baseline.py cases-dev.jsonl policy-2026 d001
```

The first run of the chat model is slow while it loads. Afterwards, a case
takes a few seconds on a laptop GPU and longer on CPU.

On Windows, if you see `UnicodeEncodeError`, run Python with UTF-8 mode:

```bash
python -X utf8 test_rag.py
```

## Troubleshooting

| Symptom | What to do |
|---|---|
| `Connection refused` to `localhost:11434` | Ollama is not running. Start it, then retry. |
| `model "qwen3:1.7b" not found` | `ollama pull qwen3:1.7b`. Copy the exact name from `ollama list`. |
| `test_rag.py` says `NotImplementedError` | You have not filled in that function yet. That is expected at the start. |
| `check.py` says `setup() raised` | Read the error. A common one is `rag.embed_texts` raising before `post_json` is reachable. |
| Every case takes minutes | The model is running on CPU. Check that Ollama sees your GPU (`ollama ps`); close other large programs. |
| `check.py` says it blocked a connection | Your code tried to reach the internet. The grading machine will block it too. |
| Chat answers contain long "thinking" text | Keep the `/no_think` marker in your prompts, or turn thinking off in the request. Thinking counts against the 30-second budget. |

## What the grading machine looks like

The same two models behind the same OpenAI-compatible API, offline, with a
10-minute `setup()` budget and 30 seconds per case. Anything that works on
your laptop should work there, as long as it reads the environment variables
and does not need the internet.
