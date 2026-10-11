"""
Redis State Manager — Inter-agent State Persistence
====================================================
Stores per-session pipeline state in Redis so each agent can read what
the previous agent produced — without tight coupling via function arguments.

Why Redis?
- In-memory: microsecond reads between pipeline steps
- TTL: sessions auto-expire after 1h, no cleanup jobs needed
- Shared across multiple FastAPI workers (horizontal scaling)
- Externally inspectable for debugging

Why an in-memory fallback?
Resilience: the app functions correctly without Redis — useful for local dev,
free-tier deployments, and Docker setups where Redis isn't provisioned.
"""

import json
import time
from typing import Optional


class _InMemory:
    """Same interface as the Redis async client (including TTL). Used as fallback."""
    def __init__(self): self._s = {}

    async def get(self, k):
        item = self._s.get(k)
        if item and item[1] is not None and item[1] < time.time():
            self._s.pop(k, None)
            return None
        return item[0] if item else None

    async def set(self, k, v, ex=None):
        now = time.time()
        # Drop expired sessions so uploaded images don't accumulate in memory
        for key in [key for key, (_, exp) in self._s.items() if exp is not None and exp < now]:
            self._s.pop(key, None)
        self._s[k] = (v, now + ex if ex else None)
        return True

    async def delete(self, k):     self._s.pop(k, None)
    async def ping(self):          return True


class RedisStateManager:

    TTL   = 3600              # Session lifetime: 1 hour
    PFX   = "mmai:session:"  # Key namespace

    def __init__(self):
        self._client  = None
        self._fallback = _InMemory()
        self._using_fallback = False

    async def _backend(self):
        if self._client or self._using_fallback:
            return self._client or self._fallback
        try:
            import redis.asyncio as aioredis
            c = aioredis.from_url(
                "redis://localhost:6379",
                encoding="utf-8", decode_responses=True,
                socket_connect_timeout=2,
            )
            await c.ping()
            self._client = c
            print("[Redis] Connected")
        except Exception as e:
            print(f"[Redis] Unavailable ({e}), using in-memory fallback")
            self._using_fallback = True
        return self._client or self._fallback

    async def ping(self) -> bool:
        if self._using_fallback: return False
        try:
            b = await self._backend()
            await b.ping(); return True
        except Exception: return False

    def _key(self, sid: str) -> str:
        return f"{self.PFX}{sid}"

    async def set_state(self, session_id: str, state: dict) -> bool:
        b = await self._backend()
        try:
            await b.set(self._key(session_id), json.dumps(state), ex=self.TTL)
            return True
        except Exception as e:
            print(f"[Redis] set_state failed: {e}"); return False

    async def get_state(self, session_id: str) -> Optional[dict]:
        b = await self._backend()
        try:
            raw = await b.get(self._key(session_id))
            return json.loads(raw) if raw else None
        except Exception as e:
            print(f"[Redis] get_state failed: {e}"); return None

    async def update_state(self, session_id: str, updates: dict) -> bool:
        current = await self.get_state(session_id) or {}
        current.update(updates)
        return await self.set_state(session_id, current)

    async def delete_session(self, session_id: str):
        b = await self._backend()
        await b.delete(self._key(session_id))
