"""Agent memory.

SessionMemory  - short-term chat history per session; Redis when REDIS_URL is
                 set, in-process otherwise; compaction once it grows too long.
LongTermStore  - semantic / episodic facts namespaced per user, with versioning
                 so conflicting updates are resolved explicitly, never silently.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .config import env, env_int


class SessionMemory:
    def __init__(self, max_messages: int | None = None):
        self.max_messages = max_messages or env_int("MEMORY_MAX_MESSAGES", 20)
        self._local: dict[str, list[dict]] = {}
        self._redis = None
        url = env("REDIS_URL")
        if url:
            try:
                import redis

                self._redis = redis.Redis.from_url(url, decode_responses=True)
                self._redis.ping()
            except Exception:
                self._redis = None

    def _key(self, user_id: str, session_id: str) -> str:
        return f"mem:{user_id}:{session_id}"  # user isolation lives in the key

    def append(self, user_id: str, session_id: str, role: str, content: str) -> None:
        item = {"role": role, "content": content, "ts": time.time()}
        key = self._key(user_id, session_id)
        if self._redis is not None:
            self._redis.rpush(key, json.dumps(item))
            self._redis.expire(key, env_int("MEMORY_TTL_S", 86400))
        else:
            self._local.setdefault(key, []).append(item)

    def get(self, user_id: str, session_id: str, last: int | None = None) -> list[dict]:
        key = self._key(user_id, session_id)
        if self._redis is not None:
            items = [json.loads(x) for x in self._redis.lrange(key, 0, -1)]
        else:
            items = list(self._local.get(key, []))
        return items[-last:] if last else items

    def compact(self, user_id: str, session_id: str, summarize: Callable[[list[dict]], str]) -> bool:
        """Replace older messages with one summary message once over the limit."""
        items = self.get(user_id, session_id)
        if len(items) <= self.max_messages:
            return False
        keep = self.max_messages // 2
        summary = {"role": "system", "content": "Summary of earlier conversation: " + summarize(items[:-keep]), "ts": time.time()}
        new_items = [summary, *items[-keep:]]
        key = self._key(user_id, session_id)
        if self._redis is not None:
            pipe = self._redis.pipeline()
            pipe.delete(key)
            for it in new_items:
                pipe.rpush(key, json.dumps(it))
            pipe.execute()
        else:
            self._local[key] = new_items
        return True


@dataclass
class Fact:
    key: str
    value: str
    kind: str = "semantic"  # semantic | episodic
    version: int = 1
    source: str = "agent"
    updated_at: float = field(default_factory=time.time)
    history: list[dict] = field(default_factory=list)


class ConflictError(Exception):
    pass


class LongTermStore:
    """In-process store; swap for Postgres by keeping the same methods.

    Conflict policy for `upsert`:
      - expected_version given and stale -> ConflictError (optimistic locking)
      - otherwise the higher-priority source wins (priority order passed in),
        and the losing value is kept in history, never dropped.
    """

    def __init__(self, source_priority: list[str] | None = None):
        self._data: dict[str, dict[str, Fact]] = {}
        self._lock = threading.Lock()
        self.priority = source_priority or ["user", "agent"]

    def _rank(self, source: str) -> int:
        return self.priority.index(source) if source in self.priority else len(self.priority)

    def upsert(
        self, user_id: str, key: str, value: str, *, kind: str = "semantic", source: str = "agent",
        expected_version: int | None = None,
    ) -> Fact:
        with self._lock:
            ns = self._data.setdefault(user_id, {})
            cur = ns.get(key)
            if cur is None:
                ns[key] = Fact(key=key, value=value, kind=kind, source=source)
                return ns[key]
            if expected_version is not None and expected_version != cur.version:
                raise ConflictError(f"{key}: expected v{expected_version}, store has v{cur.version}")
            if self._rank(source) > self._rank(cur.source):
                cur.history.append({"rejected": value, "source": source, "ts": time.time()})
                return cur
            cur.history.append({"value": cur.value, "source": cur.source, "version": cur.version})
            cur.value, cur.source, cur.version, cur.updated_at = value, source, cur.version + 1, time.time()
            return cur

    def get(self, user_id: str, key: str) -> Fact | None:
        return self._data.get(user_id, {}).get(key)

    def search(self, user_id: str, query: str, k: int = 5) -> list[Fact]:
        words = set(query.lower().split())
        facts = list(self._data.get(user_id, {}).values())
        facts.sort(key=lambda f: len(words & set(f"{f.key} {f.value}".lower().split())), reverse=True)
        return facts[:k]
