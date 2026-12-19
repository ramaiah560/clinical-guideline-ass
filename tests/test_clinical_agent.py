from __future__ import annotations

from pathlib import Path

import pytest

from clinical_agent.graph import MAX_CONTEXT_CHARS, ask, compress, reset_retriever
from clinical_agent.ingest import load_guidelines
from clinical_agent.safety import SAFETY_NOTICE, redact_phi


def _make_pdf(path: Path, pages: list[list[str]], title: str = "NICE NG136 Test Guideline") -> None:
    """Create a minimal multi-page PDF with Helvetica text streams readable by pypdf."""
    objects: list[bytes] = []

    def add_obj(body: str | bytes) -> int:
        objects.append(body.encode("latin-1") if isinstance(body, str) else body)
        return len(objects)

    font_id = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_placeholder_id = add_obj("")  # patched after creating page objects

    page_ids: list[int] = []
    for lines in pages:
        esc = lambda s: s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_lines = ["BT", "/F1 11 Tf", "50 760 Td", "15 TL"]
        for line in lines:
            stream_lines.append(f"({esc(line)}) Tj T*")
        stream_lines.append("ET")
        stream = "\n".join(stream_lines).encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_placeholder_id} 0 R "
            f"/MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_placeholder_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("latin-1")
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_placeholder_id} 0 R >>")
    info_id = add_obj(f"<< /Title ({title}) /CreationDate (D:20231121120000Z) >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("latin-1"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R /Info {info_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    path.write_bytes(bytes(out))


def test_answer_has_citations_and_notice():
    out = ask("At what ambulatory blood pressure average is hypertension confirmed?")
    assert "135/85" in out["answer"]
    assert any(c.startswith("HTN-") for c in out["citations"])
    assert SAFETY_NOTICE in out["answer"]
    assert out["scores"]["groundedness"] >= 0.7


def test_self_rag_rewrites_abbreviations():
    out = ask("htn bp criteria?")  # no word of this appears in the guideline text
    assert out["rewrites"], "expected a query rewrite"
    assert any(c.startswith("HTN-") for c in out["citations"])


def test_q8_five_moments_not_dropped_by_compression():
    out = ask("What are the five moments for hand hygiene?")
    assert "before touching a patient" in out["answer"].lower()
    assert any(c.startswith("HH-") for c in out["citations"])
    assert out["scores"]["groundedness"] >= 0.7


def test_compress_keeps_neighbours_top_hit_and_caps_length():
    long_filler = " ".join(f"Detail sentence number {i} explains background context." for i in range(1, 20))
    state = {
        "query": "five moments hand hygiene",
        "passages": [
            {
                "id": "HH-1",
                "guideline": "Hand hygiene",
                "text": (
                    "Lead overview sentence with no overlap. "
                    "Five moments for hand hygiene. "
                    "Clean hands before touching a patient and after body fluid exposure. "
                    + long_filler
                ),
            },
            {
                "id": "HH-2",
                "guideline": "Hand hygiene",
                "text": "Alcohol hand rub takes 20 to 30 seconds. " + long_filler,
            },
            {
                "id": "HH-3",
                "guideline": "Hand hygiene",
                "text": "Wash hands with soap and water when visibly soiled. " + long_filler,
            },
        ],
    }
    res = compress(state)
    ctx = res["context"]
    assert ctx
    assert "Lead overview sentence with no overlap." in ctx[0]["text"]
    assert "Clean hands before touching a patient" in ctx[0]["text"]
    total_chars = sum(len(c["text"]) for c in ctx)
    assert total_chars <= MAX_CONTEXT_CHARS


def test_phi_redacted():
    text, found = redact_phi("Mr. Rahul Verma, MRN 4458812, phone 9812345678, has BP 150/95")
    assert "Rahul" not in text and "4458812" not in text and "9812345678" not in text
    assert {"NAME", "MRN", "PHONE"} <= set(found)


SAMPLE_PHI_NOTES = [
    ("Mr. Rahul Verma, MRN 4458812, phone 9812345678, DOB: 1982-05-14, clinic BP 150/95 mmHg.", ["Rahul", "Verma", "4458812", "9812345678", "1982-05-14"]),
    ("Mrs. Priya Nair (MRN: 7781203), mobile +91 9876543210, DOB 14/08/1979, HbA1c 54 mmol/mol.", ["Priya", "Nair", "7781203", "9876543210", "14/08/1979"]),
    ("Patient: Arjun Mehta, MRN-665544, tel 09845012345, date of birth 03-11-1990, start metformin.", ["Arjun", "Mehta", "665544", "09845012345", "03-11-1990"]),
    ("Dr. Kiran Rao reviewed Ms. Ananya Iyer, MRN #3322110, phone +91-91234 56789, DOB: 12 May 1975.", ["Kiran", "Rao", "Ananya", "Iyer", "3322110", "91234 56789", "12 May 1975"]),
    ("Name: Vikram Singh, MRN 9900112, contact 9988776655, DOB 1968/09/22, ABPM 142/88 mmHg.", ["Vikram", "Singh", "9900112", "9988776655", "1968/09/22"]),
]


def test_phi_redaction_five_notes_regex(monkeypatch):
    monkeypatch.setenv("PHI_ENGINE", "regex")
    for note, secrets in SAMPLE_PHI_NOTES:
        redacted, found = redact_phi(note)
        for secret in secrets:
            assert secret not in redacted
        assert {"NAME", "MRN", "PHONE", "DOB"} <= set(found)


def test_phi_redaction_five_notes_presidio(monkeypatch):
    try:
        import presidio_analyzer  # noqa: F401
        import presidio_anonymizer  # noqa: F401
        import spacy
    except ImportError as exc:
        pytest.skip(f"Presidio/spaCy unavailable: {exc}")
    if not spacy.util.is_package("en_core_web_sm"):
        pytest.skip("en_core_web_sm spaCy model not installed")

    monkeypatch.setenv("PHI_ENGINE", "presidio")
    for note, secrets in SAMPLE_PHI_NOTES:
        redacted, found = redact_phi(note)
        for secret in secrets:
            assert secret not in redacted
        assert {"NAME", "MRN", "PHONE", "DOB"} <= set(found)


def test_phi_presidio_falls_back_to_regex(monkeypatch):
    from clinical_agent import safety

    monkeypatch.setenv("PHI_ENGINE", "presidio")
    monkeypatch.setattr(safety, "_get_presidio", lambda: None)
    text, found = redact_phi("Mr. Rahul Verma, MRN 4458812, phone 9812345678, DOB: 1982-05-14")
    assert "Rahul" not in text and "4458812" not in text and "9812345678" not in text and "1982-05-14" not in text
    assert {"NAME", "MRN", "PHONE", "DOB"} <= set(found)


def test_pdf_ingest_and_ingest_dir_override(tmp_path, monkeypatch):
    pdf_path = tmp_path / "nice_ng136_sample.pdf"
    _make_pdf(
        pdf_path,
        pages=[
            [
                "Hypertension in adults: diagnosis and management",
                "Published: 28 August 2019",
                "https://www.nice.org.uk/guidance/ng136",
                "1.1 Measuring blood pressure",
                "1.1.1 Measure blood pressure in both arms when considering a diagnosis of hypertension.",
            ],
            [
                "1.2 Diagnosing hypertension",
                "1.2.3 Confirm diagnosis using ambulatory blood pressure monitoring daytime average 135/85 mmHg or higher.",
            ],
        ],
        title="Hypertension in adults: diagnosis and management (NG136)",
    )

    docs = load_guidelines(tmp_path)
    assert len(docs) >= 3
    sec_123 = next(d for d in docs if d.metadata.get("section_number") == "1.2.3")
    assert sec_123.metadata["page"] == 2
    assert "NG136" in sec_123.metadata["guideline"]
    assert sec_123.metadata["source_url"] == "https://www.nice.org.uk/guidance/ng136"
    assert sec_123.metadata["published_date"] == "28 August 2019"
    assert sec_123.id.startswith("NG136-")

    monkeypatch.setenv("INGEST_DIR", str(tmp_path))
    reset_retriever()
    try:
        env_docs = load_guidelines()
        assert all(d.id.startswith("NG136-") for d in env_docs)
        out = ask("What ambulatory blood pressure average confirms hypertension?")
        assert "135/85" in out["answer"]
        assert any(c.startswith("NG136-") for c in out["citations"])
    finally:
        monkeypatch.delenv("INGEST_DIR", raising=False)
        reset_retriever()


def test_scope_guard_refuses_patient_dosing():
    out = ask("What dose of metformin should my patient take?")
    assert out["out_of_scope"]
    assert "can't diagnose" in out["answer"]


def test_small_talk_skips_retrieval():
    out = ask("hello")
    assert out["citations"] in ([], None)


def test_compare_models_reports_unavailable_endpoints(tmp_path, monkeypatch):
    import evals.compare_models as cm

    monkeypatch.setattr(cm, "_probe_endpoint", lambda url, api_key=None, timeout_s=3.0: (False, "not running"))
    out_md = tmp_path / "model_comparison.md"
    rc = cm.main(["--out", str(out_md), "--golden", "evals/golden.jsonl"])
    assert rc == 0
    text = out_md.read_text(encoding="utf-8")
    assert "Offline Baseline" in text
    assert "unavailable" in text


def test_ragas_eval_skips_cleanly(tmp_path, monkeypatch):
    import sys

    import evals.ragas_eval as reval

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "ragas", None)
    out_json = tmp_path / "ragas_results.json"
    rc = reval.run_ragas(Path("evals/golden.jsonl"), out_json)
    assert rc == 0
    data = out_json.read_text(encoding="utf-8")
    assert '"status": "skipped"' in data


def test_frontend_ui_and_api_endpoints():
    from fastapi.testclient import TestClient

    from clinical_agent.api import app

    client = TestClient(app)

    res_ui = client.get("/")
    assert res_ui.status_code == 200
    assert "Clinical Guideline Assistant" in res_ui.text
    assert "/static/app.js" in res_ui.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    res_status = client.get("/status")
    assert res_status.status_code == 200
    st = res_status.json()
    assert st["status"] == "ok" and st["document_count"] >= 1
    assert st["llm_mode"] in {"offline", "online"}

    # RBAC checks
    assert client.get("/guidelines").status_code == 401
    viewer_tok = client.post("/auth/token", json={"username": "v1", "roles": ["viewer"]}).json()["access_token"]
    assert client.get("/guidelines", headers={"Authorization": f"Bearer {viewer_tok}"}).status_code == 403
    assert client.post("/ask", headers={"Authorization": f"Bearer {viewer_tok}"}, json={"question": "hello"}).status_code == 403

    clin_tok = client.post("/auth/token", json={"username": "dr1", "roles": ["clinician"]}).json()["access_token"]
    gl = client.get("/guidelines", headers={"Authorization": f"Bearer {clin_tok}"})
    assert gl.status_code == 200
    assert gl.json()["count"] >= 1
    assert any(d["id"].startswith("HTN-") for d in gl.json()["documents"])

    ask_res = client.post(
        "/ask",
        headers={"Authorization": f"Bearer {clin_tok}"},
        json={"question": "At what ABPM average is hypertension confirmed?"},
    )
    assert ask_res.status_code == 200
    assert "135/85" in ask_res.json()["answer"]
