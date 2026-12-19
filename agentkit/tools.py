"""Tool registry: schemas, validation, retries, timeouts, RBAC and idempotency.

    registry = ToolRegistry()

    @registry.tool(description="Disburse a loan", idempotent=True, roles={"officer"})
    def disburse(args: DisburseArgs) -> dict: ...

    registry.call("disburse", {...}, idempotency_key="loan-42", roles={"officer"})

An idempotent tool stores (key -> result). A retry with the same key returns
the stored result instead of running the side effect again.
"""
from __future__ import annotations

import contextvars
import json
import sqlite3
import threading
import time
import typing
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from .config import env
from .observability import span


class ToolError(Exception):
    pass


class PermissionDenied(ToolError):
    pass


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[BaseModel], Any]
    retries: int = 2
    timeout_s: float = 30.0
    idempotent: bool = False
    roles: set[str] = field(default_factory=set)  # empty = anyone
    tags: set[str] = field(default_factory=set)


@dataclass
class ToolResult:
    tool: str
    ok: bool
    output: Any = None
    error: str | None = None
    attempts: int = 0
    replayed: bool = False  # True when served from the idempotency store


class IdempotencyStore:
    """SQLite-backed (key -> json result). Path from IDEMPOTENCY_DB, default in-memory."""

    def __init__(self, path: str | None = None):
        self._conn = sqlite3.connect(path or env("IDEMPOTENCY_DB", ":memory:"), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("CREATE TABLE IF NOT EXISTS idem (key TEXT PRIMARY KEY, tool TEXT, result TEXT)")
            self._conn.commit()

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self._conn.execute("SELECT result FROM idem WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, tool: str, result: Any) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO idem VALUES (?,?,?)", (key, tool, json.dumps(result, default=str)))
            self._conn.commit()


class ToolRegistry:
    def __init__(self, idempotency: IdempotencyStore | None = None, backoff_s: float = 0.2):
        self._tools: dict[str, ToolSpec] = {}
        self.idempotency = idempotency or IdempotencyStore()
        self.backoff_s = backoff_s
        self._pool = ThreadPoolExecutor(max_workers=8)

    # registration -----------------------------------------------------------
    def tool(
        self,
        description: str,
        *,
        name: str | None = None,
        retries: int = 2,
        timeout_s: float = 30.0,
        idempotent: bool = False,
        roles: set[str] | None = None,
        tags: set[str] | None = None,
    ) -> Callable:
        def deco(fn: Callable[[BaseModel], Any]) -> Callable:
            hints = typing.get_type_hints(fn)  # resolves string annotations (from __future__ import annotations)
            ann = [v for k, v in hints.items() if k != "return"]
            if not ann or not (isinstance(ann[0], type) and issubclass(ann[0], BaseModel)):
                raise TypeError(f"{fn.__name__}: first argument must be annotated with a pydantic model")
            spec = ToolSpec(
                name=name or fn.__name__,
                description=description,
                args_model=ann[0],
                fn=fn,
                retries=retries,
                timeout_s=timeout_s,
                idempotent=idempotent,
                roles=set(roles or ()),
                tags=set(tags or ()),
            )
            self._tools[spec.name] = spec
            return fn

        return deco

    # discovery --------------------------------------------------------------
    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise ToolError(f"unknown tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "parameters": t.args_model.model_json_schema()}
            for t in self._tools.values()
        ]

    def select(self, query: str, k: int = 3) -> list[ToolSpec]:
        """Dynamic tool selection: keyword overlap between query and name/description/tags."""
        words = {w for w in query.lower().replace("_", " ").split() if len(w) > 2}

        def score(t: ToolSpec) -> int:
            text = f"{t.name.replace('_', ' ')} {t.description} {' '.join(t.tags)}".lower()
            return sum(1 for w in words if w in text)

        ranked = sorted(self._tools.values(), key=score, reverse=True)
        return [t for t in ranked[:k] if score(t) > 0]

    # execution --------------------------------------------------------------
    def call(
        self,
        name: str,
        args: dict[str, Any],
        *,
        roles: set[str] | None = None,
        idempotency_key: str | None = None,
    ) -> ToolResult:
        spec = self.get(name)
        if spec.roles and not (spec.roles & set(roles or ())):
            raise PermissionDenied(f"{name} requires one of roles {sorted(spec.roles)}")
        try:
            parsed = spec.args_model.model_validate(args)
        except ValidationError as exc:
            return ToolResult(tool=name, ok=False, error=f"invalid arguments: {exc.errors()}")

        if spec.idempotent:
            if not idempotency_key:
                return ToolResult(tool=name, ok=False, error="idempotent tool called without idempotency_key")
            stored = self.idempotency.get(f"{name}:{idempotency_key}")
            if stored is not None:
                return ToolResult(tool=name, ok=True, output=stored, replayed=True)

        last_error = None
        for attempt in range(1, spec.retries + 2):
            with span(f"tool:{name}", kind="tool", attempt=attempt) as s:
                try:
                    output = self._pool.submit(spec.fn, parsed).result(timeout=spec.timeout_s)
                    if spec.idempotent:
                        self.idempotency.put(f"{name}:{idempotency_key}", name, output)
                    return ToolResult(tool=name, ok=True, output=output, attempts=attempt)
                except FutureTimeout:
                    last_error = f"timeout after {spec.timeout_s}s"
                    s.error = last_error
                except PermissionDenied:
                    raise
                except Exception as exc:  # retry on any tool failure
                    last_error = f"{type(exc).__name__}: {exc}"
                    s.error = last_error
            time.sleep(self.backoff_s * (2 ** (attempt - 1)))
        return ToolResult(tool=name, ok=False, error=last_error, attempts=spec.retries + 1)

    def call_parallel(self, calls: list[tuple[str, dict[str, Any]]], **kw) -> list[ToolResult]:
        """Run independent tool calls concurrently (like native parallel tool calls)."""
        with ThreadPoolExecutor(max_workers=max(1, len(calls))) as pool:
            # copy the context so tracing spans from worker threads land in the current run
            futures = [pool.submit(contextvars.copy_context().run, self.call, n, a, **kw) for n, a in calls]
            return [f.result() for f in futures]

    def as_langchain_tools(self) -> list:
        """Expose registered tools to LangChain / LangGraph prebuilt agents."""
        from langchain_core.tools import StructuredTool

        out = []
        for spec in self._tools.values():

            def _run(_spec=spec, **kwargs):
                res = self.call(_spec.name, kwargs)
                return res.output if res.ok else {"error": res.error}

            out.append(
                StructuredTool.from_function(
                    func=_run, name=spec.name, description=spec.description, args_schema=spec.args_model
                )
            )
        return out
