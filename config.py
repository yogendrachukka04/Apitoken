"""Centralised settings for the gateway.

Reads from environment variables (loaded from .env via python-dotenv) and
exposes a single `settings` object the rest of the code imports.
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Make `settings` populated even when this module is imported standalone
# (e.g. from router.py before main.py runs load_dotenv).
load_dotenv()


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass
class Settings:
    gateway_port: int = field(default_factory=lambda: _int_env("GATEWAY_PORT", 4000))
    gateway_api_key: str = field(default_factory=lambda: os.getenv("GATEWAY_API_KEY", ""))

    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379"))
    database_url: str = field(default_factory=lambda: os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://user:pass@localhost/gateway",
    ))

    gemini_key_1: str = field(default_factory=lambda: os.getenv("GEMINI_KEY_1", ""))
    gemini_key_2: str = field(default_factory=lambda: os.getenv("GEMINI_KEY_2", ""))
    openrouter_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_KEY", ""))
    nvidia_key: str = field(default_factory=lambda: os.getenv("NVIDIA_KEY", ""))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))


settings = Settings()
