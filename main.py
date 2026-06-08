"""Universal Agent Gateway — FastAPI entry point.

Exposes two protocol-compatible endpoints, both backed by the same router,
session store, and snapshot injector:

  * POST /v1/chat/completions  — OpenAI format  (Codex, Aider, Continue, ...)
  * POST /v1/messages          — Anthropic format (Claude Code)

For every request:

  1. Load the session from Redis (if `session_id` provided).
  2. Inject a state snapshot as a system message.
  3. Route through LiteLLM with auto-fallback across providers.
  4. Update the session with the latest action + request count.
"""

import json
import uuid
from typing import Any, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

# `config` calls load_dotenv() at import time, so importing it first guarantees
# every downstream module (router, session) sees a populated environment.
from config import settings
from memory.session import get_session, update_session
from memory.snapshot import inject_snapshot
from models import ChatRequest
from router import router

app = FastAPI(title="Universal Agent Gateway", version="0.3.0")


def verify_key(
    authorization: Optional[str],
    x_api_key: Optional[str] = None,
) -> None:
    """Validate the gateway's bearer token. Fails closed.

    Accepts either `Authorization: Bearer <key>` (OpenAI / Claude Code
    `ANTHROPIC_AUTH_TOKEN`) or `x-api-key: <key>` (Claude Code
    `ANTHROPIC_API_KEY`).
    """
    if not settings.gateway_api_key:
        # Don't accidentally run unauthenticated.
        raise HTTPException(500, "GATEWAY_API_KEY is not configured")

    candidate: Optional[str] = None
    if authorization:
        candidate = authorization.replace("Bearer ", "").strip()
    elif x_api_key:
        candidate = x_api_key.strip()

    if not candidate:
        raise HTTPException(401, "Missing Authorization or x-api-key header")
    if candidate != settings.gateway_api_key:
        raise HTTPException(401, "Invalid gateway key")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest, authorization: Optional[str] = Header(None)):
    verify_key(authorization)

    # 1. load session if provided
    session: dict = {}
    if req.session_id:
        session = await get_session(req.session_id)

    # 2. inject snapshot into messages
    messages = [m.model_dump() for m in req.messages]
    messages = inject_snapshot(messages, session)

    last_user_content = req.messages[-1].content if req.messages else ""

    # Forward extra OpenAI fields (temperature, max_tokens, top_p, etc.) to
    # LiteLLM. We exclude the gateway-specific fields and any None values.
    extra_kwargs = req.model_dump(
        exclude={"messages", "model", "stream", "session_id"},
        exclude_none=True,
    )

    # 3. route through LiteLLM (auto-fallback baked in)
    if req.stream:
        async def stream_gen():
            resp = await router.acompletion(
                model="smart-model",
                messages=messages,
                stream=True,
                **extra_kwargs,
            )
            async for chunk in resp:
                yield f"data: {chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"

            # update session after the stream completes
            if req.session_id:
                await update_session(req.session_id, {
                    "last_action": last_user_content[:120],
                    "request_count": session.get("request_count", 0) + 1,
                })

        return StreamingResponse(stream_gen(), media_type="text/event-stream")

    resp = await router.acompletion(
        model="smart-model",
        messages=messages,
        **extra_kwargs,
    )

    # 4. update session after response
    if req.session_id:
        await update_session(req.session_id, {
            "last_action": last_user_content[:120],
            "request_count": session.get("request_count", 0) + 1,
        })

    return resp.model_dump()


@app.get("/v1/sessions/{session_id}")
async def read_session(session_id: str, authorization: Optional[str] = Header(None)):
    """Inspect the current state stored for a session."""
    verify_key(authorization)
    return await get_session(session_id)


@app.post("/v1/sessions/{session_id}")
async def write_session(
    session_id: str,
    updates: dict,
    authorization: Optional[str] = Header(None),
):
    """Manually push goal / current_task / next_step into a session."""
    verify_key(authorization)
    return await update_session(session_id, updates)


# ──────────────────────────────────────────────────────────────────────────
# Anthropic-format endpoint  (for Claude Code)
# ──────────────────────────────────────────────────────────────────────────
#
# Claude Code does NOT speak OpenAI format — it POSTs to /v1/messages with
# the Anthropic Messages API shape. We translate request → OpenAI, route
# through LiteLLM, then translate response → Anthropic.


def _anthropic_content_to_text(content: Any) -> str:
    """Anthropic content can be a string or a list of typed blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif block.get("type") == "tool_result":
                    inner = block.get("content", "")
                    parts.append(_anthropic_content_to_text(inner))
                # tool_use blocks are dropped here — basic compat only
        return "\n".join(p for p in parts if p)
    return ""


def _anthropic_to_openai_messages(payload: dict) -> list:
    """Convert an Anthropic Messages payload into OpenAI chat messages."""
    out: list = []
    system = payload.get("system")
    if isinstance(system, list):  # newer claude API allows blocks
        system = _anthropic_content_to_text(system)
    if system:
        out.append({"role": "system", "content": system})
    for msg in payload.get("messages", []):
        out.append({
            "role": msg.get("role", "user"),
            "content": _anthropic_content_to_text(msg.get("content", "")),
        })
    return out


def _openai_to_anthropic_response(openai_resp: dict, model: str) -> dict:
    """Convert an OpenAI chat-completion response into Anthropic shape."""
    choice = (openai_resp.get("choices") or [{}])[0]
    msg = choice.get("message", {}) or {}
    text = msg.get("content") or ""
    finish = choice.get("finish_reason") or "stop"
    stop_reason = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "content_filter": "end_turn",
    }.get(finish, "end_turn")
    usage = openai_resp.get("usage") or {}
    return {
        "id": openai_resp.get("id") or f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def _sse(event: str, data: Any) -> str:
    """Format a single Server-Sent-Events frame."""
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def _delta_text(chunk: Any) -> str:
    """Pull the text delta out of a LiteLLM stream chunk safely."""
    choices = getattr(chunk, "choices", None) or []
    if not choices:
        return ""
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return ""
    return getattr(delta, "content", "") or ""


@app.post("/v1/messages")
async def anthropic_messages(
    request: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
):
    """Anthropic-format endpoint used by Claude Code."""
    verify_key(authorization, x_api_key)
    payload = await request.json()

    session_id = payload.get("session_id") or payload.get("metadata", {}).get("session_id")
    session: dict = {}
    if session_id:
        session = await get_session(session_id)

    messages = _anthropic_to_openai_messages(payload)
    messages = inject_snapshot(messages, session)

    last_user = next(
        (m["content"] for m in reversed(messages) if m["role"] == "user"),
        "",
    )

    extra_kwargs: dict = {}
    if "max_tokens" in payload:
        extra_kwargs["max_tokens"] = payload["max_tokens"]
    if "temperature" in payload:
        extra_kwargs["temperature"] = payload["temperature"]
    if "top_p" in payload:
        extra_kwargs["top_p"] = payload["top_p"]
    if "stop_sequences" in payload:
        extra_kwargs["stop"] = payload["stop_sequences"]

    requested_model = payload.get("model", "claude-passthrough")

    if payload.get("stream"):
        async def stream_gen():
            resp = await router.acompletion(
                model="smart-model",
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
                **extra_kwargs,
            )
            msg_id = f"msg_{uuid.uuid4().hex[:24]}"
            output_tokens = 0  # populated from final chunk's usage block (if any)

            # Anthropic streams a sequence of typed events.
            yield _sse("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": requested_model,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            })
            yield _sse("content_block_start", {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            })
            async for chunk in resp:
                # LiteLLM streams a final usage chunk when include_usage is on.
                # Best-effort: non-OpenAI providers (Gemini/NIM/Ollama) may not
                # populate this, in which case output_tokens stays 0.
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    output_tokens = (
                        getattr(usage, "completion_tokens", None)
                        or (usage.get("completion_tokens", 0) if isinstance(usage, dict) else 0)
                    )
                delta = _delta_text(chunk)
                if not delta:
                    continue
                yield _sse("content_block_delta", {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": delta},
                })
            yield _sse("content_block_stop", {
                "type": "content_block_stop",
                "index": 0,
            })
            yield _sse("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            })
            yield _sse("message_stop", {"type": "message_stop"})

            if session_id:
                await update_session(session_id, {
                    "last_action": last_user[:120],
                    "request_count": session.get("request_count", 0) + 1,
                })

        return StreamingResponse(stream_gen(), media_type="text/event-stream")

    resp = await router.acompletion(
        model="smart-model",
        messages=messages,
        **extra_kwargs,
    )
    out = _openai_to_anthropic_response(resp.model_dump(), requested_model)

    if session_id:
        await update_session(session_id, {
            "last_action": last_user[:120],
            "request_count": session.get("request_count", 0) + 1,
        })
    return out
