"""Scope guard and PHI redaction. Decision support only: no diagnosis or dosing for a specific patient."""
from __future__ import annotations

import logging
import re

from agentkit.config import env
from agentkit.security import redact_pii

log = logging.getLogger(__name__)

OUT_OF_SCOPE = re.compile(
    r"\b(what|which) dose\b|\bhow (much|many) .* should (i|he|she|they|the patient) take\b|"
    r"\bdo i have\b|\bdiagnose (me|him|her|this patient)\b|\bprescribe\b",
    re.IGNORECASE,
)
NAME_AFTER_TITLE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Patient|Name)[.:]?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?")
IN_PHONE_SPACED = re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
DOB_MONTH_TEXT = re.compile(
    r"\b(?:DOB|date of birth|born)[:\s]+\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}\b",
    re.IGNORECASE,
)

REFUSAL = ("I can summarise what the guidelines say, but I can't diagnose a specific patient or choose a dose. "
           "Please use the guideline sections below together with clinical judgement and local prescribing references.")
SAFETY_NOTICE = "Decision support only. Check the cited guideline and use clinical judgement."

_PRESIDIO_STATE: dict | None = None
_PRESIDIO_UNAVAILABLE = False

_PRESIDIO_ENTITIES = ["PERSON", "MRN", "IN_PHONE", "PHONE_NUMBER", "DOB", "EMAIL_ADDRESS", "CREDIT_CARD"]
_ENTITY_TO_LABEL = {
    "PERSON": "NAME",
    "MRN": "MRN",
    "IN_PHONE": "PHONE",
    "PHONE_NUMBER": "PHONE",
    "DOB": "DOB",
    "EMAIL_ADDRESS": "EMAIL",
    "CREDIT_CARD": "CARD",
}


def _regex_redact(text: str) -> tuple[str, dict]:
    res = redact_pii(text)
    out = res.text
    found = dict(res.found)

    out, n_name = NAME_AFTER_TITLE.subn("[NAME]", out)
    if n_name:
        found["NAME"] = found.get("NAME", 0) + n_name

    out, n_phone = IN_PHONE_SPACED.subn("[PHONE]", out)
    if n_phone:
        found["PHONE"] = found.get("PHONE", 0) + n_phone

    out, n_dob = DOB_MONTH_TEXT.subn("[DOB]", out)
    if n_dob:
        found["DOB"] = found.get("DOB", 0) + n_dob

    return out, found


def _get_presidio():
    global _PRESIDIO_STATE, _PRESIDIO_UNAVAILABLE
    if _PRESIDIO_STATE is not None:
        return _PRESIDIO_STATE
    if _PRESIDIO_UNAVAILABLE:
        return None
    try:
        from presidio_analyzer import (
            AnalyzerEngine,
            Pattern,
            PatternRecognizer,
            RecognizerRegistry,
        )
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_anonymizer import AnonymizerEngine
        from presidio_anonymizer.entities import OperatorConfig

        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
            }
        )
        nlp_engine = provider.create_engine()
        registry = RecognizerRegistry()
        try:
            registry.load_predefined_recognizers(nlp_engine=nlp_engine)
        except TypeError:
            registry.load_predefined_recognizers()

        mrn_rec = PatternRecognizer(
            supported_entity="MRN",
            patterns=[Pattern("mrn_pattern", r"\bMRN[:#\s-]*\d{5,10}\b", 0.9)],
            context=["mrn", "medical", "record", "patient"],
        )
        in_phone_rec = PatternRecognizer(
            supported_entity="IN_PHONE",
            patterns=[Pattern("in_phone_pattern", r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)", 0.85)],
            context=["phone", "mobile", "contact", "tel", "call"],
        )
        dob_rec = PatternRecognizer(
            supported_entity="DOB",
            patterns=[
                Pattern(
                    "dob_labeled",
                    r"\b(?:DOB|date of birth|born)[:\s]*(?:\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})\b",
                    0.95,
                ),
                Pattern(
                    "dob_numeric",
                    r"\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/](?:19|20)\d{2}\b",
                    0.75,
                ),
            ],
            context=["dob", "birth", "born", "age"],
        )
        registry.add_recognizer(mrn_rec)
        registry.add_recognizer(in_phone_rec)
        registry.add_recognizer(dob_rec)

        analyzer = AnalyzerEngine(nlp_engine=nlp_engine, registry=registry, supported_languages=["en"])
        anonymizer = AnonymizerEngine()
        operators = {
            entity: OperatorConfig("replace", {"new_value": f"[{label}]"})
            for entity, label in _ENTITY_TO_LABEL.items()
        }
        _PRESIDIO_STATE = {
            "analyzer": analyzer,
            "anonymizer": anonymizer,
            "operators": operators,
        }
        return _PRESIDIO_STATE
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        _PRESIDIO_UNAVAILABLE = True
        log.warning("Presidio unavailable (%s); falling back to regex PHI redactor", exc)
        return None


def _presidio_redact(text: str) -> tuple[str, dict] | None:
    engines = _get_presidio()
    if engines is None:
        return None
    results = engines["analyzer"].analyze(text=text, entities=_PRESIDIO_ENTITIES, language="en")
    anonymized = engines["anonymizer"].anonymize(
        text=text,
        analyzer_results=results,
        operators=engines["operators"],
    )
    found: dict[str, int] = {}
    for item in anonymized.items:
        label = _ENTITY_TO_LABEL.get(item.entity_type, item.entity_type)
        found[label] = found.get(label, 0) + 1

    # Catch any remaining regex-specific patterns (e.g. PAN/AADHAAR/IFSC or titled names missed by NER)
    out, extra_found = _regex_redact(anonymized.text)
    for k, v in extra_found.items():
        found[k] = found.get(k, 0) + v
    return out, found


def redact_phi(text: str) -> tuple[str, dict]:
    if (env("PHI_ENGINE", "regex") or "regex").strip().lower() == "presidio":
        res = _presidio_redact(text)
        if res is not None:
            return res
    return _regex_redact(text)


def out_of_scope(question: str) -> bool:
    return bool(OUT_OF_SCOPE.search(question))
