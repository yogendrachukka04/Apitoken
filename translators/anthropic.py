"""Anthropic Messages API ↔ OpenAI Chat Completions translator.

Why this module exists
----------------------
Claude Code (and any client built on the `anthropic` SDK) sends requests in
the Anthropic Messages format and expects Anthropic-format responses.
LiteLLM / our `Router` speaks OpenAI Chat Completions. This module bridges
the two in both directions, including:

* `tools` declarations  (Anthropic `input_schema` ⇄ OpenAI `function.parameters`)
* `tool_choice`         (auto / any / specific tool)
* `tool_use` blocks     (assistant: emits structured tool calls)
* `tool_result` blocks  (user: returns tool execution output)
* Streaming             (Anthropic SSE typed events vs OpenAI chunked deltas)

Tool-call IDs are passed through unchanged so the round-trip works regardless
of which side originated the id (Claude Code uses `toolu_*`, OpenAI servers
use `call_*`; we don't care, we just preserve whatever string we see).
"""

from __future__ import annotations

import json
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple


# ─── helpers ─────────────────────────────────────────────────────────────


def _stringify(value: Any) -> str:
    """Coerce arbitrary content into a string safely."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _flatten_blocks_to_text(content: Any) -> str:
    """Best-effort: pull all `text` blocks out of an Anthropic content list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return ""


def _tool_result_to_string(content: Any) -> str:
    """An Anthropic tool_result.content can be a string or a list of blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return _flatten_blocks_to_text(content) or _stringify(content)
    return _stringify(content)


# ─── request: Anthropic → OpenAI ─────────────────────────────────────────


def translate_tools(anthropic_tools: Optional[List[dict]]) -> Optional[List[dict]]:
    """Wrap each Anthropic tool in OpenAI's `{type: function, function: {...}}`."""
    if not anthropic_tools:
        return None
    out: List[dict] = []
    for t in anthropic_tools:
        if not isinstance(t, dict):
            continue
        out.append({
            "type": "function",
            "function": {
                "name": t.get("name"),
                "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            },
        })
    return out or None


def translate_tool_choice(anthropic_choice: Any) -> Any:
    """Map Anthropic tool_choice shape to OpenAI's."""
    if anthropic_choice is None:
        return None
    if isinstance(anthropic_choice, str):
        return anthropic_choice  # already a simple "auto" / "none"
    if not isinstance(anthropic_choice, dict):
        return None
    kind = anthropic_choice.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "tool":
        return {
            "type": "function",
            "function": {"name": anthropic_choice.get("name")},
        }
    if kind == "none":
        return "none"
    return None


def translate_messages(
    anthropic_messages: List[dict],
    system: Any = None,
) -> List[dict]:
    """Convert a list of Anthropic messages into OpenAI chat messages.

    Rules:
      * `system` (string or text-block list) becomes a leading system message.
      * Assistant `tool_use` blocks become `tool_calls[]` on a single
        assistant message; any sibling text blocks are merged into `content`.
      * User `tool_result` blocks become standalone `role:tool` messages
        (one per result), preserving `tool_use_id` → `tool_call_id`.
      * Mixed user content (text + tool_results) is split: tool messages are
        emitted first (so they answer the prior assistant turn), then any
        residual user text follows.
    """
    out: List[dict] = []

    if system:
        sys_text = _flatten_blocks_to_text(system) if isinstance(system, list) else system
        if sys_text:
            out.append({"role": "system", "content": sys_text})

    for msg in anthropic_messages or []:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        # Plain string shortcut.
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            out.append({"role": role, "content": _stringify(content)})
            continue

        if role == "assistant":
            text_parts: List[str] = []
            tool_calls: List[dict] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": block.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(
                                block.get("input") or {},
                                ensure_ascii=False,
                            ),
                        },
                    })
            assistant_msg: Dict[str, Any] = {"role": "assistant"}
            assistant_msg["content"] = "".join(text_parts) or None
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            out.append(assistant_msg)
            continue

        # role == "user" (or any non-assistant): split tool_results out
        tool_messages: List[dict] = []
        text_parts = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "tool_result":
                tool_messages.append({
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id") or "",
                    "content": _tool_result_to_string(block.get("content", "")),
                })
            elif btype == "text":
                text_parts.append(block.get("text", ""))

        out.extend(tool_messages)
        if text_parts:
            out.append({"role": role, "content": "".join(text_parts)})

    return out


def translate_request(payload: dict) -> Tuple[List[dict], Dict[str, Any]]:
    """Convert a full Anthropic Messages payload into OpenAI router kwargs.

    Returns `(messages, extra_kwargs)` ready to splat into
    `router.acompletion(messages=messages, **extra_kwargs)`.
    """
    messages = translate_messages(
        payload.get("messages") or [],
        system=payload.get("system"),
    )

    extra: Dict[str, Any] = {}
    if "max_tokens" in payload:
        extra["max_tokens"] = payload["max_tokens"]
    if "temperature" in payload:
        extra["temperature"] = payload["temperature"]
    if "top_p" in payload:
        extra["top_p"] = payload["top_p"]
    if "stop_sequences" in payload:
        extra["stop"] = payload["stop_sequences"]

    tools = translate_tools(payload.get("tools"))
    if tools:
        extra["tools"] = tools
    choice = translate_tool_choice(payload.get("tool_choice"))
    if choice is not None:
        extra["tool_choice"] = choice

    return messages, extra


# ─── response: OpenAI → Anthropic ────────────────────────────────────────


_STOP_REASON_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}


def translate_response(openai_resp: dict, model: str) -> dict:
    """Convert a non-streaming OpenAI Chat response to Anthropic shape."""
    choice = (openai_resp.get("choices") or [{}])[0]
    msg = choice.get("message", {}) or {}

    content_blocks: List[dict] = []

    text = msg.get("content")
    if text:
        content_blocks.append({"type": "text", "text": text})

    for tc in msg.get("tool_calls") or []:
        fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
        raw_args = fn.get("arguments") or "{}"
        try:
            parsed_input = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            # Some providers emit incomplete JSON; pass through as a string blob.
            parsed_input = {"_raw_arguments": raw_args}
        content_blocks.append({
            "type": "tool_use",
            "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
            "name": fn.get("name", ""),
            "input": parsed_input,
        })

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    finish = choice.get("finish_reason") or "stop"
    stop_reason = _STOP_REASON_MAP.get(finish, "end_turn")

    usage = openai_resp.get("usage") or {}
    return {
        "id": openai_resp.get("id") or f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "content": content_blocks,
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


# ─── streaming: OpenAI chunks → Anthropic SSE events ─────────────────────


def _sse(event: str, data: Any) -> str:
    """Format a single SSE frame in the shape Claude Code expects."""
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def _chunk_choice_delta(chunk: Any) -> Optional[Any]:
    """Extract `chunk.choices[0].delta` safely (works on objects or dicts)."""
    if isinstance(chunk, dict):
        choices = chunk.get("choices") or []
        if not choices:
            return None
        return (choices[0] or {}).get("delta")
    choices = getattr(chunk, "choices", None) or []
    if not choices:
        return None
    return getattr(choices[0], "delta", None)


def _chunk_finish_reason(chunk: Any) -> Optional[str]:
    if isinstance(chunk, dict):
        choices = chunk.get("choices") or []
        if not choices:
            return None
        return (choices[0] or {}).get("finish_reason")
    choices = getattr(chunk, "choices", None) or []
    if not choices:
        return None
    return getattr(choices[0], "finish_reason", None)


def _chunk_usage(chunk: Any) -> Optional[Any]:
    return chunk.get("usage") if isinstance(chunk, dict) else getattr(chunk, "usage", None)


def _delta_field(delta: Any, name: str, default: Any = None) -> Any:
    if delta is None:
        return default
    if isinstance(delta, dict):
        return delta.get(name, default)
    return getattr(delta, name, default)


async def stream_to_anthropic(
    openai_stream: AsyncIterator[Any],
    model: str,
) -> AsyncIterator[str]:
    """Translate an OpenAI stream (LiteLLM chunks) into Anthropic SSE events.

    Emits the full lifecycle:
      message_start
        content_block_start  (text)         ─┐
        content_block_delta… (text_delta)    │ optional, only if any text
        content_block_stop                   ┘
        content_block_start  (tool_use)     ─┐ one set per tool_call index
        content_block_delta… (input_json)    │
        content_block_stop                   ┘
      message_delta  (final stop_reason + usage)
      message_stop
    """
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"

    # We start `message_start` immediately and keep `content_block_*` lazy:
    # only open a block when we have data of that kind, close on type switch.
    message_started = False

    text_block_index: Optional[int] = None  # the int index used by Anthropic
    tool_block_indexes: Dict[int, int] = {}  # openai_idx -> anthropic_idx
    next_index = 0
    open_block_index: Optional[int] = None  # which block is currently OPEN

    finish_reason: Optional[str] = None
    output_tokens = 0
    input_tokens = 0

    def start_message():
        return _sse("message_start", {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        })

    yield start_message()
    message_started = True

    def open_text_block(idx: int) -> str:
        return _sse("content_block_start", {
            "type": "content_block_start",
            "index": idx,
            "content_block": {"type": "text", "text": ""},
        })

    def open_tool_block(idx: int, tool_id: str, name: str) -> str:
        return _sse("content_block_start", {
            "type": "content_block_start",
            "index": idx,
            "content_block": {
                "type": "tool_use",
                "id": tool_id,
                "name": name,
                "input": {},
            },
        })

    def close_block(idx: int) -> str:
        return _sse("content_block_stop", {
            "type": "content_block_stop",
            "index": idx,
        })

    async for chunk in openai_stream:
        # capture usage if present
        usage = _chunk_usage(chunk)
        if usage is not None:
            if isinstance(usage, dict):
                output_tokens = usage.get("completion_tokens", output_tokens) or output_tokens
                input_tokens = usage.get("prompt_tokens", input_tokens) or input_tokens
            else:
                output_tokens = getattr(usage, "completion_tokens", output_tokens) or output_tokens
                input_tokens = getattr(usage, "prompt_tokens", input_tokens) or input_tokens

        finish = _chunk_finish_reason(chunk)
        if finish:
            finish_reason = finish

        delta = _chunk_choice_delta(chunk)
        if delta is None:
            continue

        # ── text delta ──
        text_delta = _delta_field(delta, "content")
        if text_delta:
            if text_block_index is None:
                text_block_index = next_index
                next_index += 1
                # close any open tool block first (rare but possible)
                if open_block_index is not None and open_block_index != text_block_index:
                    yield close_block(open_block_index)
                yield open_text_block(text_block_index)
                open_block_index = text_block_index
            elif open_block_index != text_block_index:
                # came back to text after a tool block — re-open is invalid
                # in Anthropic's protocol, but in practice this happens; emit
                # delta into the existing text block index anyway.
                if open_block_index is not None:
                    yield close_block(open_block_index)
                yield open_text_block(text_block_index)
                open_block_index = text_block_index

            yield _sse("content_block_delta", {
                "type": "content_block_delta",
                "index": text_block_index,
                "delta": {"type": "text_delta", "text": text_delta},
            })

        # ── tool_call deltas ──
        tool_calls = _delta_field(delta, "tool_calls") or []
        for tc in tool_calls:
            if isinstance(tc, dict):
                openai_idx = tc.get("index", 0)
                tc_id = tc.get("id")
                fn = tc.get("function") or {}
                fn_name = fn.get("name")
                args_chunk = fn.get("arguments") or ""
            else:
                openai_idx = getattr(tc, "index", 0) or 0
                tc_id = getattr(tc, "id", None)
                fn = getattr(tc, "function", None)
                fn_name = getattr(fn, "name", None) if fn else None
                args_chunk = (getattr(fn, "arguments", "") if fn else "") or ""

            ant_idx = tool_block_indexes.get(openai_idx)
            if ant_idx is None:
                ant_idx = next_index
                next_index += 1
                tool_block_indexes[openai_idx] = ant_idx
                # close whatever was open before (text or earlier tool)
                if open_block_index is not None and open_block_index != ant_idx:
                    yield close_block(open_block_index)
                yield open_tool_block(
                    ant_idx,
                    tc_id or f"toolu_{uuid.uuid4().hex[:24]}",
                    fn_name or "",
                )
                open_block_index = ant_idx

            if args_chunk:
                yield _sse("content_block_delta", {
                    "type": "content_block_delta",
                    "index": ant_idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": args_chunk,
                    },
                })

    # close whichever block is still open
    if open_block_index is not None:
        yield close_block(open_block_index)

    stop_reason = _STOP_REASON_MAP.get(finish_reason or "stop", "end_turn")
    yield _sse("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    })
    yield _sse("message_stop", {"type": "message_stop"})

    # silence "unused" warning for message_started; kept for readability
    _ = message_started
