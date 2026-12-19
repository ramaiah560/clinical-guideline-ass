"""FastAPI helpers shared by every project: app factory, health, demo login."""
from __future__ import annotations

import time
import uuid

from fastapi import FastAPI, Request
from pydantic import BaseModel

from .config import env
from .llm import get_llm
from .security import create_token


class LoginRequest(BaseModel):
    username: str
    roles: list[str]


def create_app(title: str, description: str = "") -> FastAPI:
    app = FastAPI(title=title, description=description, version="0.1.0")

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        response.headers["x-latency-ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
        return response

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "llm_mode": "offline" if get_llm().offline else "online"}

    if env("DEMO_LOGIN", "1") == "1":

        @app.post("/auth/token", tags=["auth"])
        def login(req: LoginRequest) -> dict:
            """Demo only: issues a token for any username/roles. Replace with a real IdP."""
            return {"access_token": create_token(req.username, req.roles), "token_type": "bearer"}

    return app
