# Universal Agent Gateway

Route Claude Code, Codex, Hermes, OpenClaude, and any OpenAI-compatible agent
through one smart gateway with **automatic fallback**, **session memory**, and
**state snapshots** for seamless mid-task provider failover.

Speaks both wire formats on the same port:

* `POST /v1/chat/completions` — OpenAI shape (Codex, Aider, Continue, Cline, …)
* `POST /v1/messages` — Anthropic shape (Claude Code)

Full connection guide: [`docs/CONNECTING_AGENTS.md`](docs/CONNECTING_AGENTS.md).

```
[ Agent ]  →  http://localhost:4000/v1  →  [ LiteLLM Router ]
                                              ├─ Gemini key 1
                                              ├─ Gemini key 2
                                              ├─ OpenRouter
                                              ├─ NVIDIA NIM
                                              └─ Ollama (local)
```

## Layout

```
gateway/
├── main.py          # FastAPI app entry
├── router.py        # LiteLLM routing logic
├── config.py        # provider keys & settings
├── models.py        # Pydantic request/response
├── memory/
│   ├── session.py   # Redis session manager  (V2)
│   └── snapshot.py  # state snapshot injector (V3)
├── .env.example
└── requirements.txt
```

## Quick start

```bash
cd gateway
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# fill in GEMINI_KEY_1, GEMINI_KEY_2, OPENROUTER_KEY, NVIDIA_KEY, GATEWAY_API_KEY

# start Redis (V2 / V3 require it)
docker run -d --name redis-gateway -p 6379:6379 redis:7-alpine

uvicorn main:app --host 0.0.0.0 --port 4000 --reload
```

Health check:
```bash
curl http://localhost:4000/health
# {"status":"ok"}
```

## Versions

| Version | Adds                                            |
|---------|-------------------------------------------------|
| V1      | Multi-provider key routing + 429 / 5xx fallback |
| V2      | Redis-backed session memory                     |
| V3      | State snapshot injected into every request      |

All three layers are wired in `main.py`.

## Connecting agents

| Agent          | Config                          | base_url                       |
|----------------|---------------------------------|--------------------------------|
| Claude Code    | `ANTHROPIC_BASE_URL` env var    | `http://localhost:4000`        |
| Codex CLI      | `~/.codex/config.yaml`          | `http://localhost:4000/v1`     |
| Hermes         | provider config JSON            | `http://localhost:4000/v1`     |
| OpenClaw       | environment / settings          | `http://localhost:4000/v1`     |
| OpenAI SDK     | `base_url` param                | `http://localhost:4000/v1`     |

### Python OpenAI SDK example

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:4000/v1",
    api_key="my-secret-key",  # gateway key
)

resp = client.chat.completions.create(
    model="smart-model",
    messages=[{"role": "user", "content": "Write auth middleware"}],
    extra_body={"session_id": "my-session-abc"},
)
print(resp.choices[0].message.content)
```

### Claude Code

```bash
export ANTHROPIC_BASE_URL=http://localhost:4000
export ANTHROPIC_API_KEY=my-secret-key
claude
```

### Codex CLI — `~/.codex/config.yaml`

```yaml
model: smart-model
provider:
  name: gateway
  baseURL: http://localhost:4000/v1
  apiKey: my-secret-key
```

## Endpoints

| Method | Path                              | Purpose                                   |
|--------|-----------------------------------|-------------------------------------------|
| GET    | `/health`                         | Liveness check                            |
| POST   | `/v1/chat/completions`            | OpenAI-compatible chat (streams too)      |
| POST   | `/v1/messages`                    | Anthropic-compatible chat for Claude Code |
| GET    | `/v1/sessions/{session_id}`       | Inspect session state                     |
| POST   | `/v1/sessions/{session_id}`       | Push goal / task / next_step updates      |

## How failover works

1. Agent sends request with `session_id`.
2. Gateway loads session from Redis.
3. Snapshot (`goal`, `current_task`, `last_action`, …) is injected as a
   system message.
4. LiteLLM hits the first healthy provider; on `429` / `5xx` it tries the
   next one in the chain — the snapshot travels with the request, so the
   new provider continues seamlessly.
5. On success the gateway updates the session with the latest action.

## Week-one checklist

- [ ] Gateway boots on port 4000 and `/health` returns ok
- [ ] At least 2 Gemini API keys in `.env`
- [ ] LiteLLM router defined with all 5 providers
- [ ] 429 fallback tested: disable key 1, confirm key 2 picks up
- [ ] Claude Code pointing at gateway and responding
- [ ] Redis running and `session.py` can read/write
- [ ] Snapshot injector tested with a dummy session
- [ ] Full end-to-end: agent → gateway → snapshot → provider → response
