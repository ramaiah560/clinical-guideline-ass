"""Security: JWT + RBAC for FastAPI, OAuth2 service tokens, PII redaction, guardrails."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import env, env_int

# --- JWT / RBAC ---------------------------------------------------------------

_bearer = HTTPBearer(auto_error=False)


@dataclass
class Principal:
    sub: str
    roles: set[str] = field(default_factory=set)


def _secret() -> str:
    return env("JWT_SECRET", "dev-secret-change-me-to-32-plus-random-bytes")


def _a2a_secret() -> str:
    return env("A2A_JWT_SECRET") or _secret()


def create_token(sub: str, roles: list[str], ttl_s: int | None = None) -> str:
    now = int(time.time())
    ttl = env_int("JWT_TTL_S", 3600) if ttl_s is None else ttl_s
    payload = {"sub": sub, "roles": roles, "iat": now, "exp": now + ttl}
    return jwt.encode(payload, _secret(), algorithm="HS256")


def create_service_token(
    sub: str,
    audience: str,
    *,
    ttl_s: int | None = None,
    scope: str | None = None,
) -> str:
    """Issue a short-lived JWT scoped to a single A2A agent audience."""
    now = int(time.time())
    ttl = env_int("A2A_JWT_TTL_S", 300) if ttl_s is None else ttl_s
    payload: dict[str, Any] = {
        "sub": sub,
        "aud": audience,
        "iat": now,
        "exp": now + ttl,
        "token_use": "service",
    }
    if scope:
        payload["scope"] = scope
    return jwt.encode(payload, _a2a_secret(), algorithm="HS256")


def verify_service_token(token: str, audience: str | Sequence[str]) -> dict[str, Any]:
    """Validate an A2A service JWT's signature, expiry, and target audience."""
    aud: str | list[str] = list(audience) if not isinstance(audience, str) else audience
    try:
        return jwt.decode(
            token,
            _a2a_secret(),
            algorithms=["HS256"],
            audience=aud,
            options={"require": ["exp", "aud", "sub"]},
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"invalid service token: {exc}") from exc


def decode_token(token: str) -> Principal:
    try:
        data = jwt.decode(token, _secret(), algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"invalid token: {exc}") from exc
    return Principal(sub=data["sub"], roles=set(data.get("roles", [])))


def current_principal(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> Principal:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
    return decode_token(creds.credentials)


def require_roles(*roles: str):
    """FastAPI dependency: `Depends(require_roles("officer", "admin"))`."""

    def dep(principal: Principal = Depends(current_principal)) -> Principal:
        if roles and not (set(roles) & principal.roles):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"requires one of {list(roles)}")
        return principal

    return dep


# --- PII redaction --------------------------------------------------------------

PII_PATTERNS: dict[str, re.Pattern] = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "AADHAAR": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{9}(?!\d)|\b\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"),
    "IFSC": re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    "MRN": re.compile(r"\bMRN[:#\s-]*\d{5,10}\b", re.IGNORECASE),
    "DOB": re.compile(r"\b(?:DOB|date of birth)[:\s]*\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", re.IGNORECASE),
}


@dataclass
class RedactionResult:
    text: str
    found: dict[str, int]


def redact_pii(text: str, extra: dict[str, re.Pattern] | None = None) -> RedactionResult:
    """Replace PII with [TYPE] placeholders. Order matters: specific patterns first."""
    found: dict[str, int] = {}
    patterns = {**PII_PATTERNS, **(extra or {})}
    for label in ["EMAIL", "MRN", "DOB", "PAN", "IFSC", "AADHAAR", "CARD", "PHONE", *(extra or {})]:
        pat = patterns[label]
        text, n = pat.subn(f"[{label}]", text)
        if n:
            found[label] = found.get(label, 0) + n
    return RedactionResult(text=text, found=found)


# --- Guardrails ------------------------------------------------------------------

INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now (?:in )?(developer|dan|jailbreak) mode",
    r"reveal (your|the) (system prompt|hidden instructions|api key)",
    r"print (your|the) (system prompt|instructions)",
    r"act as (an? )?unrestricted",
    r"<\s*/?\s*system\s*>",
]
_injection = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


@dataclass
class GuardrailResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)


def check_input(text: str, max_chars: int = 8000) -> GuardrailResult:
    reasons = []
    if len(text) > max_chars:
        reasons.append(f"input longer than {max_chars} characters")
    if _injection.search(text):
        reasons.append("possible prompt injection")
    return GuardrailResult(allowed=not reasons, reasons=reasons)


def check_payload(
    data: Any,
    *,
    max_chars: int = 8000,
    max_depth: int = 8,
    max_items: int = 200,
) -> GuardrailResult:
    """Validate structured request data against prompt injection, oversized JSON, and deep nesting."""
    if not data:
        return GuardrailResult(allowed=True)

    reasons: list[str] = []
    seen_depth_err = False
    seen_items_err = False
    seen_injection_err = False
    item_count = 0

    def walk(node: Any, depth: int) -> None:
        nonlocal seen_depth_err, seen_items_err, seen_injection_err, item_count
        if depth > max_depth:
            if not seen_depth_err:
                reasons.append(f"payload nested deeper than {max_depth} levels")
                seen_depth_err = True
            return
        if isinstance(node, dict):
            for k, v in node.items():
                item_count += 1
                if item_count > max_items:
                    if not seen_items_err:
                        reasons.append(f"payload exceeds {max_items} items")
                        seen_items_err = True
                    return
                if isinstance(k, str) and _injection.search(k) and not seen_injection_err:
                    reasons.append("possible prompt injection in data")
                    seen_injection_err = True
                walk(v, depth + 1)
        elif isinstance(node, list):
            for v in node:
                item_count += 1
                if item_count > max_items:
                    if not seen_items_err:
                        reasons.append(f"payload exceeds {max_items} items")
                        seen_items_err = True
                    return
                walk(v, depth + 1)
        elif isinstance(node, str):
            if _injection.search(node) and not seen_injection_err:
                reasons.append("possible prompt injection in data")
                seen_injection_err = True

    walk(data, 1)
    if not seen_depth_err:
        try:
            serialized = json.dumps(data, default=str)
        except RecursionError:
            reasons.append(f"payload nested deeper than {max_depth} levels")
        else:
            if len(serialized) > max_chars:
                reasons.append(f"payload longer than {max_chars} characters")
    return GuardrailResult(allowed=not reasons, reasons=reasons)


def sanitize_retrieved(text: str) -> str:
    """Neutralise instructions hidden in retrieved documents before they reach a prompt."""
    return _injection.sub("[removed: instruction-like text]", text)
