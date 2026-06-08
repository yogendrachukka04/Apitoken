"""Redis-backed session manager.

Each agent request can carry a `session_id`. The gateway stores goal,
current task, last action, modified files, etc., so state survives provider
switches.

Example session shape:
{
  "session_id": "abc123",
  "goal": "Build authentication system",
  "current_task": "JWT middleware",
  "last_action": "Created auth.py",
  "provider_used": "gemini-key-1",
  "request_count": 12
}
"""

import json
from typing import Optional

import redis.asyncio as aioredis

from config import settings

redis_client: Optional[aioredis.Redis] = None
SESSION_TTL = 3600  # 1 hour


async def get_redis() -> aioredis.Redis:
    """Lazy-initialise the Redis connection."""
    global redis_client
    if not redis_client:
        redis_client = await aioredis.from_url(
            settings.redis_url,
            decode_responses=True,
        )
    return redis_client


async def get_session(session_id: str) -> dict:
    """Return the stored session dict, or {} if none exists."""
    r = await get_redis()
    data = await r.get(f"session:{session_id}")
    return json.loads(data) if data else {}


async def update_session(session_id: str, updates: dict) -> dict:
    """Merge `updates` into the existing session and refresh its TTL."""
    r = await get_redis()
    current = await get_session(session_id)
    current.update(updates)
    await r.setex(
        f"session:{session_id}",
        SESSION_TTL,
        json.dumps(current),
    )
    return current


async def delete_session(session_id: str) -> None:
    """Remove a session entirely."""
    r = await get_redis()
    await r.delete(f"session:{session_id}")
