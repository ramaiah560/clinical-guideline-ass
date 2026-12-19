"""LangGraph checkpointer: Postgres when configured, in-memory otherwise."""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver

from .config import env

_saver = None


def get_checkpointer():
    """Postgres (durable, survives restarts) if CHECKPOINT_DB_URL is set and
    `langgraph-checkpoint-postgres` is installed; otherwise MemorySaver."""
    global _saver
    if _saver is not None:
        return _saver
    url = env("CHECKPOINT_DB_URL")
    if url:
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg import Connection

            conn = Connection.connect(url, autocommit=True, prepare_threshold=0)
            _saver = PostgresSaver(conn)
            _saver.setup()
            return _saver
        except Exception as exc:  # fall back but say so
            print(f"[agentkit] Postgres checkpointer unavailable ({exc}); using MemorySaver")
    _saver = MemorySaver()
    return _saver
