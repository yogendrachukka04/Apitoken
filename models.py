"""Pydantic request/response schemas for the gateway."""

from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    """OpenAI-compatible chat completion request with optional `session_id`.

    Agents pass `session_id` either as a top-level field (custom clients) or
    inside `extra_body` (OpenAI SDK). `extra="allow"` lets through any
    additional OpenAI fields (top_p, presence_penalty, …) without rejection;
    they are forwarded to LiteLLM in `main.py`.
    """

    model_config = ConfigDict(extra="allow")

    model: str = "smart-model"
    messages: List[Message]
    stream: bool = False
    session_id: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
