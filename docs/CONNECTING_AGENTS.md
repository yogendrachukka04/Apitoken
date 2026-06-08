# Connecting agents to the gateway

The gateway speaks **two protocols** on the same port:

| Endpoint                       | Protocol  | Used by                                         |
|-------------------------------|-----------|-------------------------------------------------|
| `POST /v1/chat/completions`   | OpenAI    | Codex, Aider, Continue, Cline, Roo-Code, Hermes, OpenClaude, gemini-cli, qwen-code, opencode, crush, goose, gptme, any `openai`/`litellm` SDK |
| `POST /v1/messages`           | Anthropic | Claude Code (and Anthropic-SDK-based agents)    |

> **Note:** Hermes Agent and OpenClaude / OpenClaw are community projects whose
> config keys move quickly. The snippets below match the current README at the
> time of writing — always cross-check the upstream repo before debugging.

Both endpoints share the same router, session store, and snapshot injector. From an agent's point of view, you only ever change two things:

1. **`base_url`** → `http://localhost:4000` (Anthropic) or `http://localhost:4000/v1` (OpenAI)
2. **`api_key`** → the value of `GATEWAY_API_KEY` in your `.env`

---

## 1. Claude Code  *(Anthropic format)*

Claude Code is the only agent in this list that uses the Anthropic Messages API. It will hit `/v1/messages` on the gateway.

### Option A — environment variables (simplest)

The gateway accepts **both** `Authorization: Bearer ...` and `x-api-key: ...`,
so either of these works:

```bash
export ANTHROPIC_BASE_URL=http://localhost:4000
export ANTHROPIC_AUTH_TOKEN=my-secret-key      # sent as `Authorization: Bearer ...`
# — OR —
# export ANTHROPIC_API_KEY=my-secret-key       # sent as `x-api-key: ...`

# Optional, useful behind proxies:
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
export API_TIMEOUT_MS=1200000

claude            # launches normally, now routes through the gateway
```

### Option B — `~/.claude/settings.json` (persistent)

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:4000",
    "ANTHROPIC_AUTH_TOKEN": "my-secret-key",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"
  }
}
```

> **Note on `BASE_URL`** — it must NOT include `/v1`. Claude Code appends `/v1/messages` itself.

---

## 2. OpenAI Codex CLI  *(OpenAI format, TOML config)*

The current Codex CLI uses TOML, **not** YAML (the older HTML guide was wrong on this).

### `~/.codex/config.toml`

```toml
model = "smart-model"
model_provider = "gateway"

[model_providers.gateway]
name = "Universal Agent Gateway"
base_url = "http://localhost:4000/v1"
env_key = "GATEWAY_API_KEY"
# Optional custom headers:
# http_headers = { "X-Trace" = "codex" }
```

```bash
export GATEWAY_API_KEY=my-secret-key   # raw key only — Codex prepends `Bearer ` itself
codex
```

### Quick override (keeps default provider name)

```toml
openai_base_url = "http://localhost:4000/v1"
```

```bash
export OPENAI_API_KEY=my-secret-key
```

---

## 3. Aider  *(OpenAI format, env vars)*

```bash
export OPENAI_API_BASE=http://localhost:4000/v1
export OPENAI_API_KEY=my-secret-key

aider --model openai/smart-model
```

The `openai/` prefix tells Aider to treat it as an OpenAI-compatible endpoint regardless of the model id.

For persistence add the same vars to `~/.bashrc` / `~/.zshrc`, or to a `.env` file in your project root.

---

## 4. Continue.dev  *(VS Code / JetBrains)*

`~/.continue/config.yaml`:

```yaml
models:
  - name: Gateway
    provider: openai
    model: smart-model
    apiBase: http://localhost:4000/v1
    apiKey: my-secret-key
    roles: [chat, edit, apply]

# Optional autocomplete model
tabAutocompleteModel:
  name: Gateway autocomplete
  provider: openai
  model: smart-model
  apiBase: http://localhost:4000/v1
  apiKey: my-secret-key
```

---

## 5. Cline / Roo-Code  *(VS Code, GUI)*

There's no config file to copy — set it through the extension panel:

1. Open the Cline (or Roo-Code) sidebar.
2. Click the gear icon → API Provider.
3. Select **"OpenAI Compatible"**.
4. **Base URL:** `http://localhost:4000/v1`
5. **API Key:** `my-secret-key`
6. **Model ID:** `smart-model`
7. (Cline) toggle **"Stream"** on; leave **"Compute use"** off unless you've added tool-call support.

---

## 6. Hermes Agent  *(Nous Research)*

Hermes uses a YAML/JSON provider config. Add a custom OpenAI-compatible provider:

```yaml
# ~/.hermes/config.yaml  (or wherever your Hermes install reads from)
providers:
  gateway:
    type: openai
    base_url: http://localhost:4000/v1
    api_key_env: GATEWAY_API_KEY
    model: smart-model

active_provider: gateway
```

```bash
export GATEWAY_API_KEY=my-secret-key
hermes
```

If your Hermes build prefers env vars only:

```bash
export OPENAI_BASE_URL=http://localhost:4000/v1
export OPENAI_API_KEY=my-secret-key
```

> Always cross-check the README of the specific Hermes fork you installed — the project moves fast and key names sometimes change.

---

## 7. OpenClaude / OpenClaw  *(community Claude Code clones)*

Most variants honour the standard OpenAI env vars:

```bash
# .env in the OpenClaude project root
OPENAI_API_BASE=http://localhost:4000/v1
OPENAI_API_KEY=my-secret-key
LLM_MODEL=smart-model
```

If your fork forwards Anthropic-format requests (some do, since they imitate Claude Code), point it at the **Anthropic** endpoint instead:

```bash
ANTHROPIC_BASE_URL=http://localhost:4000
ANTHROPIC_API_KEY=my-secret-key
```

---

## 8. Any Python `openai` SDK agent

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:4000/v1",
    api_key="my-secret-key",
)

resp = client.chat.completions.create(
    model="smart-model",
    messages=[{"role": "user", "content": "Write auth middleware"}],
    extra_body={"session_id": "feature-auth"},  # enables memory + snapshots
)
print(resp.choices[0].message.content)
```

## 9. Any Python `anthropic` SDK agent

```python
from anthropic import Anthropic

client = Anthropic(
    base_url="http://localhost:4000",          # NO /v1 suffix
    api_key="my-secret-key",
)

resp = client.messages.create(
    model="claude-3-5-sonnet-latest",
    max_tokens=1024,
    system="You are a helpful coding assistant.",
    messages=[{"role": "user", "content": "Write auth middleware"}],
)
print(resp.content[0].text)
```

## 10. cURL  *(for sanity-checking the gateway itself)*

OpenAI shape:
```bash
curl -s http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer my-secret-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "smart-model",
    "messages": [{"role":"user","content":"ping"}],
    "session_id": "demo-1"
  }'
```

Anthropic shape (Claude Code's wire format):
```bash
curl -s http://localhost:4000/v1/messages \
  -H "x-api-key: my-secret-key" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-3-5-sonnet-latest",
    "max_tokens": 256,
    "system": "You are helpful",
    "messages": [{"role":"user","content":"ping"}]
  }'
```

---

## Enabling memory + snapshots from any agent

The `session_id` field is what unlocks V2 (Redis memory) and V3 (snapshot injection). Any agent that lets you pass extra body fields can use it:

| Client            | How to pass `session_id`                          |
|-------------------|---------------------------------------------------|
| OpenAI Python SDK | `extra_body={"session_id": "..."}`                |
| Anthropic SDK     | `metadata={"session_id": "..."}`                  |
| cURL              | top-level field in the JSON body                  |
| Aider/Codex/etc.  | not directly — use `POST /v1/sessions/{id}` from a wrapper script before launch |

Manually seeding a session before a long task:
```bash
curl -s http://localhost:4000/v1/sessions/feature-auth \
  -H "Authorization: Bearer my-secret-key" \
  -H "Content-Type: application/json" \
  -d '{
    "goal": "Build authentication system",
    "current_task": "JWT middleware",
    "next_step": "Add refresh-token rotation"
  }'
```

After that, every request that carries `session_id=feature-auth` (or that the agent tags via `metadata.session_id`) will get the snapshot prepended automatically — even after the gateway falls over from Gemini → OpenRouter → NVIDIA → Ollama.

---

## Cheat sheet

| Agent              | Protocol  | Base URL                       | Key var                     |
|--------------------|-----------|--------------------------------|-----------------------------|
| Claude Code        | Anthropic | `http://localhost:4000`        | `ANTHROPIC_AUTH_TOKEN`      |
| Codex CLI          | OpenAI    | `http://localhost:4000/v1`     | `GATEWAY_API_KEY` (TOML)    |
| Aider              | OpenAI    | `http://localhost:4000/v1`     | `OPENAI_API_KEY`            |
| Continue.dev       | OpenAI    | `http://localhost:4000/v1`     | `apiKey:` in YAML           |
| Cline / Roo-Code   | OpenAI    | `http://localhost:4000/v1`     | UI field                    |
| Hermes             | OpenAI    | `http://localhost:4000/v1`     | `OPENAI_API_KEY`            |
| OpenClaude         | OpenAI*   | `http://localhost:4000/v1`     | `OPENAI_API_KEY`            |
| Python `openai`    | OpenAI    | `http://localhost:4000/v1`     | `api_key=`                  |
| Python `anthropic` | Anthropic | `http://localhost:4000`        | `api_key=`                  |

\* Some OpenClaude forks speak Anthropic; switch to `http://localhost:4000` if so.

### Catch-all for any other OpenAI-compatible CLI

`gemini-cli`, `qwen-code`, `opencode`, `crush`, `goose`, `gptme`, and most
community coding agents accept the standard OpenAI env vars. Two lines wire
them up:

```bash
export OPENAI_API_BASE=http://localhost:4000/v1   # some tools use OPENAI_BASE_URL
export OPENAI_API_KEY=my-secret-key
```

If the tool ignores `OPENAI_API_BASE`, look in its README for one of:
`OPENAI_BASE_URL`, `LLM_BASE_URL`, `API_BASE`, or a `base_url`/`apiBase` field
in its config file.
