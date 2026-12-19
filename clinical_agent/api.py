from __future__ import annotations

import logging
from pathlib import Path

from fastapi import Depends
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agentkit.api import create_app
from agentkit.config import env
from agentkit.llm import get_llm
from agentkit.observability import start_run
from agentkit.security import Principal, require_roles

from .graph import ask, retriever
from .safety import redact_phi

log = logging.getLogger("clinical_agent")
STATIC_DIR = Path(__file__).resolve().parent / "static"
app = create_app("Clinical Guideline Assistant", "Self-RAG over clinical guidelines on a local LLM; PHI never leaves the server")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=4000)


@app.get("/", include_in_schema=False)
def ui_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/status")
def status_endpoint() -> dict:
    ingest_dir = env("INGEST_DIR")
    docs = retriever().docs
    return {
        "status": "ok",
        "llm_mode": "offline" if get_llm().offline else "online",
        "phi_engine": (env("PHI_ENGINE", "regex") or "regex").strip().lower(),
        "ingest_mode": "custom" if ingest_dir else "demo",
        "ingest_dir": ingest_dir or "data/guidelines",
        "demo_login": env("DEMO_LOGIN", "1") == "1",
        "document_count": len(docs),
    }


@app.get("/guidelines")
def guidelines_endpoint(_: Principal = Depends(require_roles("clinician"))) -> dict:
    docs = retriever().docs
    return {
        "ingest_dir": env("INGEST_DIR") or "data/guidelines",
        "count": len(docs),
        "documents": [
            {"id": d.id, "text": d.text, "metadata": d.metadata}
            for d in docs
        ],
    }


@app.post("/ask")
def ask_endpoint(body: Question, p: Principal = Depends(require_roles("clinician"))) -> dict:
    # log only the redacted text: traces and logs never contain PHI
    log.info("question from %s: %s", p.sub, redact_phi(body.question)[0])
    with start_run() as run:
        out = ask(body.question)
    return {**out, "trace": run.summary()}
