"""Minimal Agent2Agent (A2A) protocol: Agent Card, JSON-RPC server & SSE streaming, client.

Server side (FastAPI):
    app.include_router(build_a2a_router(card, handler))
exposes
    GET  /.well-known/agent.json   -> Agent Card (discovery)
    POST /a2a                      -> JSON-RPC: message/send, message/stream, tasks/get, tasks/cancel

The handler receives the message text and data parts and returns a dict that
becomes the task artifact. Raise InputRequired to move the task to
`input-required`; the caller then sends another message with the same taskId.
Task states: submitted -> working -> (input-required) -> completed | failed | canceled.
"""
from __future__ import annotations

import json
import threading
import uuid
from typing import Any, Callable, Iterator

import httpx
from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import env
from .security import verify_service_token


class AgentSkill(BaseModel):
    id: str
    name: str
    description: str
    tags: list[str] = []
    examples: list[str] = []


class AgentCard(BaseModel):
    name: str
    description: str
    url: str
    version: str = "0.1.0"
    protocolVersion: str = "0.3.0"
    capabilities: dict[str, bool] = Field(default_factory=lambda: {"streaming": True, "pushNotifications": False})
    defaultInputModes: list[str] = ["text", "data"]
    defaultOutputModes: list[str] = ["text", "data"]
    skills: list[AgentSkill] = []
    securitySchemes: dict[str, Any] = Field(default_factory=lambda: {"bearer": {"type": "http", "scheme": "bearer"}})


class TaskStatusUpdateEvent(BaseModel):
    kind: str = "status-update"
    taskId: str
    contextId: str
    status: dict[str, Any]
    final: bool = False


class TaskArtifactUpdateEvent(BaseModel):
    kind: str = "artifact-update"
    taskId: str
    contextId: str
    artifact: dict[str, Any]
    append: bool = False
    lastChunk: bool = True


class InputRequired(Exception):
    def __init__(self, question: str):
        super().__init__(question)
        self.question = question


Handler = Callable[[str, dict, list[dict]], dict]  # (text, data, history) -> artifact


class TaskStore:
    def __init__(self):
        self._tasks: dict[str, dict] = {}
        self._lock = threading.Lock()

    def get(self, task_id: str) -> dict | None:
        return self._tasks.get(task_id)

    def save(self, task: dict) -> None:
        with self._lock:
            self._tasks[task["id"]] = task


def _parts(message: dict) -> tuple[str, dict]:
    text, data = [], {}
    for p in message.get("parts", []):
        if p.get("kind") == "text":
            text.append(p.get("text", ""))
        elif p.get("kind") == "data":
            data.update(p.get("data", {}))
    return "\n".join(text), data


def _authorize(authorization: str | None, card: AgentCard) -> None:
    """Enforce A2A_AUTH=oauth2 (JWT audience + signature + expiry) or A2A_SHARED_TOKEN."""
    mode = (env("A2A_AUTH") or ("shared" if env("A2A_SHARED_TOKEN") else "none")).strip().lower()
    if mode == "oauth2":
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "missing A2A bearer token")
        token = authorization[len("Bearer "):].strip()
        aud_env = env("A2A_AUDIENCE")
        audiences = (
            [a.strip() for a in aud_env.split(",") if a.strip()]
            if aud_env
            else [card.name, *(s.id for s in card.skills)]
        )
        verify_service_token(token, audiences)
    elif mode == "shared":
        shared = env("A2A_SHARED_TOKEN")
        if shared and authorization != f"Bearer {shared}":
            raise HTTPException(401, "invalid A2A credentials")


def build_a2a_router(card: AgentCard, handler: Handler, store: TaskStore | None = None) -> APIRouter:
    router = APIRouter()
    tasks = store or TaskStore()

    @router.get("/.well-known/agent.json")
    def agent_card() -> dict:
        return card.model_dump()

    def _prepare(params: dict) -> tuple[dict, str, dict]:
        msg = params.get("message", {})
        task_id = msg.get("taskId")
        task = tasks.get(task_id) if task_id else None
        if task is None:
            task = {
                "id": task_id or uuid.uuid4().hex,
                "contextId": msg.get("contextId") or uuid.uuid4().hex,
                "kind": "task",
                "status": {"state": "submitted"},
                "history": [],
                "artifacts": [],
            }
        task["history"].append(msg)
        text, data = _parts(msg)
        # merge data from earlier turns so input-required follow-ups keep context
        merged: dict = {}
        for m in task["history"]:
            merged.update(_parts(m)[1])
        merged.update(data)
        return task, text, merged

    def _run_handler(task: dict, text: str, merged: dict) -> dict | None:
        """Execute handler and update task status/artifacts. Returns artifact dict if completed."""
        try:
            artifact_data = handler(text, merged, task["history"])
            artifact = {"artifactId": uuid.uuid4().hex, "parts": [{"kind": "data", "data": artifact_data}]}
            task["artifacts"] = [artifact]
            task["status"] = {"state": "completed"}
            tasks.save(task)
            return artifact
        except InputRequired as ir:
            task["status"] = {
                "state": "input-required",
                "message": {"role": "agent", "parts": [{"kind": "text", "text": ir.question}]},
            }
        except Exception as exc:
            task["status"] = {"state": "failed", "message": {"role": "agent", "parts": [{"kind": "text", "text": str(exc)}]}}
        tasks.save(task)
        return None

    def _send(params: dict) -> dict:
        task, text, merged = _prepare(params)
        task["status"] = {"state": "working"}
        _run_handler(task, text, merged)
        return task

    def _stream(rid: Any, params: dict) -> StreamingResponse:
        task, text, merged = _prepare(params)

        def _sse(event_name: str, payload: BaseModel) -> str:
            frame = {"jsonrpc": "2.0", "id": rid, "result": payload.model_dump()}
            return f"event: {event_name}\ndata: {json.dumps(frame, default=str)}\n\n"

        def _events() -> Iterator[str]:
            task["status"] = {"state": "submitted"}
            tasks.save(task)
            yield _sse(
                "TaskStatusUpdateEvent",
                TaskStatusUpdateEvent(taskId=task["id"], contextId=task["contextId"], status=task["status"], final=False),
            )
            task["status"] = {"state": "working"}
            tasks.save(task)
            yield _sse(
                "TaskStatusUpdateEvent",
                TaskStatusUpdateEvent(taskId=task["id"], contextId=task["contextId"], status=task["status"], final=False),
            )
            artifact = _run_handler(task, text, merged)
            if artifact is not None:
                yield _sse(
                    "TaskArtifactUpdateEvent",
                    TaskArtifactUpdateEvent(
                        taskId=task["id"],
                        contextId=task["contextId"],
                        artifact=artifact,
                        append=False,
                        lastChunk=True,
                    ),
                )
            yield _sse(
                "TaskStatusUpdateEvent",
                TaskStatusUpdateEvent(taskId=task["id"], contextId=task["contextId"], status=task["status"], final=True),
            )

        return StreamingResponse(
            _events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/a2a")
    def rpc(body: dict, authorization: str | None = Header(default=None)):
        _authorize(authorization, card)
        rid, method, params = body.get("id"), body.get("method"), body.get("params", {})
        if method == "message/stream":
            return _stream(rid, params)
        try:
            if method == "message/send":
                result = _send(params)
            elif method == "tasks/get":
                result = tasks.get(params.get("id", "")) or _err("task not found")
            elif method == "tasks/cancel":
                t = tasks.get(params.get("id", ""))
                if t and t["status"]["state"] not in {"completed", "failed"}:
                    t["status"] = {"state": "canceled"}
                    tasks.save(t)
                result = t or _err("task not found")
            else:
                return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}}
        except _RpcError as e:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32001, "message": str(e)}}
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    return router


class _RpcError(Exception):
    pass


def _err(msg: str):
    raise _RpcError(msg)


class A2AClient:
    """Talks to any A2A server. Pass `http=TestClient(app)` in tests."""

    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        http: Any | None = None,
        timeout: float = 60,
        token_provider: Callable[[], str | None] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.http = http or httpx.Client(timeout=timeout)
        self._token = token
        self._token_provider = token_provider

    @property
    def headers(self) -> dict[str, str]:
        tok = self._token_provider() if self._token_provider else (self._token or env("A2A_SHARED_TOKEN"))
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    def _url(self, path: str) -> str:
        return path if self.base_url == "" else f"{self.base_url}{path}"

    def card(self) -> AgentCard:
        r = self.http.get(self._url("/.well-known/agent.json"))
        r.raise_for_status()
        return AgentCard.model_validate(r.json())

    def _build_message(self, text: str = "", data: dict | None = None, task_id: str | None = None) -> dict:
        parts: list[dict] = []
        if text:
            parts.append({"kind": "text", "text": text})
        if data:
            parts.append({"kind": "data", "data": data})
        msg: dict[str, Any] = {"role": "user", "messageId": uuid.uuid4().hex, "parts": parts}
        if task_id:
            msg["taskId"] = task_id
        return msg

    def _rpc(self, method: str, params: dict) -> dict:
        body = {"jsonrpc": "2.0", "id": uuid.uuid4().hex, "method": method, "params": params}
        r = self.http.post(self._url("/a2a"), json=body, headers=self.headers)
        r.raise_for_status()
        out = r.json()
        if "error" in out:
            raise RuntimeError(out["error"]["message"])
        return out["result"]

    def send(self, text: str = "", data: dict | None = None, task_id: str | None = None) -> dict:
        return self._rpc("message/send", {"message": self._build_message(text, data, task_id)})

    def stream(self, text: str = "", data: dict | None = None, task_id: str | None = None) -> Iterator[dict]:
        """Send `message/stream` and yield TaskStatusUpdateEvent / TaskArtifactUpdateEvent dicts."""
        body = {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex,
            "method": "message/stream",
            "params": {"message": self._build_message(text, data, task_id)},
        }
        with self.http.stream("POST", self._url("/a2a"), json=body, headers=self.headers) as r:
            r.raise_for_status()
            for raw_line in r.iter_lines():
                line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                out = json.loads(line[5:].strip())
                if "error" in out:
                    raise RuntimeError(out["error"]["message"])
                yield out.get("result", out)

    def get_task(self, task_id: str) -> dict:
        return self._rpc("tasks/get", {"id": task_id})

    @staticmethod
    def artifact_data(task: dict) -> dict:
        artifacts = task.get("artifacts", [])
        if not artifacts and "artifact" in task:
            artifacts = [task["artifact"]]
        for a in artifacts:
            for p in a.get("parts", []):
                if p.get("kind") == "data":
                    return p["data"]
        return {}
