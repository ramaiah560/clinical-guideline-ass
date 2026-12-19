"""LLM router with provider fallback and an offline mode.

Providers are tried in the order given by LLM_PROVIDERS (default:
groq,gemini,openrouter,ollama). A provider is used only when its key is set
(Ollama needs OLLAMA_ENABLED=1). All of them speak the OpenAI Chat
Completions API, so one client class covers every provider.

When no provider is configured, or LLM_MODE=offline, every call uses the
`fallback` the caller supplies: a deterministic rule-based answer. That keeps
every project runnable and testable with no API keys at all.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Sequence, TypeVar

from pydantic import BaseModel

from .config import env, env_bool, env_float
from .observability import span

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

Messages = str | Sequence[tuple[str, str]]


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    key_env: str | None
    model_env: str
    default_model: str


PROVIDERS: dict[str, Provider] = {
    "groq": Provider("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "GROQ_MODEL", "llama-3.3-70b-versatile"),
    "gemini": Provider(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "gemini-2.5-flash",
    ),
    "openrouter": Provider(
        "openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "OPENROUTER_MODEL", "qwen/qwen3-32b:free"
    ),
    "openai": Provider("openai", "https://api.openai.com/v1", "OPENAI_API_KEY", "OPENAI_MODEL", "gpt-4o-mini"),
    "ollama": Provider("ollama", "http://localhost:11434/v1", None, "OLLAMA_MODEL", "qwen2.5:7b-instruct"),
}


def _active_providers() -> list[Provider]:
    if env("LLM_MODE", "auto") == "offline":
        return []
    order = [p.strip() for p in env("LLM_PROVIDERS", "groq,gemini,openrouter,ollama").split(",") if p.strip()]
    active = []
    for name in order:
        p = PROVIDERS.get(name)
        if p is None:
            continue
        if p.name == "ollama":
            if env_bool("OLLAMA_ENABLED"):
                active.append(p)
        elif env(p.key_env or ""):
            active.append(p)
    return active


def _client(p: Provider, temperature: float):
    from langchain_openai import ChatOpenAI  # imported lazily: offline mode needs no client

    base_url = env("OLLAMA_BASE_URL", p.base_url) if p.name == "ollama" else p.base_url
    return ChatOpenAI(
        model=env(p.model_env, p.default_model),
        base_url=base_url,
        api_key=env(p.key_env) if p.key_env else "ollama",
        temperature=temperature,
        timeout=env_float("LLM_TIMEOUT_S", 60),
        max_retries=1,
    )


def _to_messages(messages: Messages) -> list[tuple[str, str]]:
    return [("user", messages)] if isinstance(messages, str) else list(messages)


class LLM:
    """Call `chat` for text and `structured` for pydantic output."""

    def __init__(self, temperature: float = 0.0):
        self.temperature = temperature

    @property
    def offline(self) -> bool:
        return not _active_providers()

    def chat(self, messages: Messages, fallback: Callable[[], str] | None = None) -> str:
        for p in _active_providers():
            with span(f"llm:{p.name}", kind="llm", provider=p.name) as s:
                try:
                    resp = _client(p, self.temperature).invoke(_to_messages(messages))
                    usage = getattr(resp, "usage_metadata", None) or {}
                    s.attrs.update(tokens_in=usage.get("input_tokens", 0), tokens_out=usage.get("output_tokens", 0))
                    return str(resp.content)
                except Exception as exc:  # try next provider
                    s.error = str(exc)[:200]
                    log.warning("provider %s failed: %s", p.name, exc)
        if fallback is None:
            raise RuntimeError("No LLM provider available and no offline fallback given")
        with span("llm:offline", kind="llm", provider="offline"):
            return fallback()

    def structured(self, messages: Messages, schema: type[T], fallback: Callable[[], T] | None = None) -> T:
        for p in _active_providers():
            with span(f"llm:{p.name}", kind="llm", provider=p.name, schema=schema.__name__) as s:
                try:
                    runnable = _client(p, self.temperature).with_structured_output(schema, include_raw=True)
                    out = runnable.invoke(_to_messages(messages))
                    raw = out.get("raw")
                    usage = getattr(raw, "usage_metadata", None) or {}
                    s.attrs.update(tokens_in=usage.get("input_tokens", 0), tokens_out=usage.get("output_tokens", 0))
                    if out.get("parsed") is not None:
                        return out["parsed"]
                    raise ValueError(f"unparsable output: {out.get('parsing_error')}")
                except Exception as exc:
                    s.error = str(exc)[:200]
                    log.warning("provider %s structured call failed: %s", p.name, exc)
        if fallback is None:
            raise RuntimeError("No LLM provider available and no offline fallback given")
        with span("llm:offline", kind="llm", provider="offline", schema=schema.__name__):
            return fallback()

    def chat_model(self):
        """A LangChain chat model with .with_fallbacks across providers (for bind_tools / prebuilt agents)."""
        providers = _active_providers()
        if not providers:
            return None
        models = [_client(p, self.temperature) for p in providers]
        return models[0].with_fallbacks(models[1:]) if len(models) > 1 else models[0]


def get_llm(temperature: float = 0.0) -> LLM:
    return LLM(temperature=temperature)
