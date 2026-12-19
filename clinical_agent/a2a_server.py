"""Expose the clinical guideline assistant over A2A.

    uvicorn clinical_agent.a2a_server:app --port 9003
PHI is redacted inside the agent; run with a local model (OLLAMA_ENABLED=1) for real use.
"""
from __future__ import annotations

from agentkit.a2a import AgentCard, AgentSkill, build_a2a_router
from agentkit.api import create_app
from agentkit.config import env

from .graph import ask

CARD = AgentCard(
    name="clinical-agent",
    description="Clinical guideline answers with citations (decision support only)",
    url=env("PUBLIC_URL", "http://localhost:9003"),
    skills=[AgentSkill(id="clinical", name="Guideline Q&A", description="Answers from clinical guidelines with citations",
                       tags=["clinical", "guideline", "hypertension", "diabetes", "blood", "pressure", "hba1c", "medical", "hygiene"],
                       examples=["What HbA1c target applies for diet-managed adults?"])],
)


def handle(text: str, data: dict, history: list) -> dict:
    out = ask(text)
    return {"answer": out["answer"], "citations": out["citations"], "out_of_scope": out["out_of_scope"]}


app = create_app("clinical-agent (A2A)")
app.include_router(build_a2a_router(CARD, handle))
