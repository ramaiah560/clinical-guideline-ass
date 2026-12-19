"""This agent speaks A2A: Agent Card discovery and a completed task."""
from fastapi.testclient import TestClient

from agentkit.a2a import A2AClient


def test_agent_card_and_task(tmp_path, monkeypatch):
    monkeypatch.setenv("CRICKET_DB", str(tmp_path / "cricket.db"))
    from clinical_agent.a2a_server import app

    client = A2AClient("", http=TestClient(app))
    card = client.card()
    assert card.skills and card.skills[0].tags
    task = client.send(text='What HbA1c target applies for adults managed by diet?', data={})
    assert task["status"]["state"] == "completed", task["status"]
    assert 'answer' in A2AClient.artifact_data(task)
