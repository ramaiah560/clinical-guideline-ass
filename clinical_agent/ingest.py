"""Load guideline markdown or PDF files into section-level documents with metadata."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from agentkit.config import env
from agentkit.rag import Document, chunk_text

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "guidelines"

_UNITS = {"mg", "mcg", "ug", "g", "kg", "ml", "l", "dl", "mmol", "mol", "mmhg", "cm", "mm", "m",
          "hours", "hour", "hrs", "hr", "minutes", "minute", "mins", "min", "seconds", "sec",
          "days", "day", "weeks", "week", "months", "month", "years", "year", "percent", "%"}
_MULTI_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+){1,4})\s+(.+)$")
_NAMED_HEADING_RE = re.compile(r"^\s*(?:Section|Part|Chapter)\s+([A-Za-z0-9.]+)\s*[:.-]?\s+(.+)$", re.IGNORECASE)
_BOILERPLATE_RE = re.compile(
    r"^(?:©\s*NICE\b.*|All rights reserved\.?|Page\s+\d+\s+of\s+\d+|NICE guideline\s*\[?[A-Z]+\d+\]?)\s*$",
    re.IGNORECASE,
)
_KNOWN_GUIDELINES = {
    "ng136": {
        "id": "NG136",
        "guideline": "Hypertension in adults: diagnosis and management (NICE NG136)",
        "source_url": "https://www.nice.org.uk/guidance/ng136",
    },
    "ng28": {
        "id": "NG28",
        "guideline": "Type 2 diabetes in adults: management (NICE NG28)",
        "source_url": "https://www.nice.org.uk/guidance/ng28",
    },
    "hand_hygiene": {
        "id": "HH",
        "guideline": "WHO Guidelines on Hand Hygiene in Health Care",
        "source_url": "https://iris.who.int/handle/10665/44102",
    },
}


def _front_matter(text: str) -> tuple[dict, str]:
    m = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    if not m:
        return {}, text
    meta = dict(line.split(": ", 1) for line in m.group(1).splitlines() if ": " in line)
    return meta, text[m.end():]


def _load_markdown(path: Path) -> list[Document]:
    docs = []
    meta, body = _front_matter(path.read_text(encoding="utf-8"))
    for i, para in enumerate(p.strip() for p in body.split("\n\n") if p.strip()):
        section = para.split(".", 1)[0]  # paragraphs start with "Section. ..."
        docs.append(Document(
            id=f"{meta.get('id', path.stem)}-{i + 1}",
            text=para,
            metadata={"guideline": meta.get("title", path.stem), "section": section, "source": meta.get("source", "")},
        ))
    return docs


def _parse_pdf_date(raw: str | None) -> str:
    if not raw:
        return ""
    m = re.search(r"(\d{4})(\d{2})(\d{2})", str(raw))
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return str(raw).strip()


def _infer_pdf_metadata(path: Path, reader, first_pages_text: str, sidecar: dict | None = None) -> dict[str, str]:
    sidecar = sidecar or {}
    stem_low = path.stem.lower()
    text_low = first_pages_text.lower()

    known: dict[str, str] = {}
    for key, info in _KNOWN_GUIDELINES.items():
        if key in stem_low or key in text_low or (key == "hand_hygiene" and "hand hygiene" in text_low):
            known = info
            break

    pdf_meta = reader.metadata or {}
    raw_title = str(pdf_meta.get("/Title") or "").strip()
    if raw_title.lower().startswith("microsoft word"):
        raw_title = ""

    guideline = (
        sidecar.get("guideline")
        or sidecar.get("title")
        or known.get("guideline")
        or raw_title
        or path.stem.replace("_", " ").strip()
    )

    url_match = re.search(r"https?://[^\s)\]>]+", first_pages_text)
    source_url = (
        sidecar.get("source_url")
        or sidecar.get("source")
        or known.get("source_url")
        or (url_match.group(0).rstrip(".,;") if url_match else "")
    )

    date_match = re.search(
        r"(?:Last updated|Published|Publication date)\s*[:\-]?\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4}|\d{4}-\d{2}-\d{2})",
        first_pages_text,
        re.IGNORECASE,
    )
    published_date = (
        sidecar.get("published_date")
        or (date_match.group(1).strip() if date_match else "")
        or _parse_pdf_date(pdf_meta.get("/CreationDate"))
    )

    source_id = (
        sidecar.get("id")
        or known.get("id")
        or re.sub(r"[^A-Z0-9]+", "", path.stem.upper())[:12]
        or "PDF"
    )

    return {
        "id": str(source_id),
        "guideline": str(guideline),
        "source_url": str(source_url),
        "published_date": str(published_date),
    }


def _match_heading(line: str) -> tuple[str, str] | None:
    m = _MULTI_NUM_RE.match(line)
    if m:
        num, rest = m.group(1), m.group(2).strip()
        first_word = rest.split(None, 1)[0].rstrip(".,:;").lower() if rest else ""
        if first_word in _UNITS:
            return None
        # Single-dot numbers (e.g. 1.2) require an alphabetic heading start to avoid decimals
        if num.count(".") == 1 and not re.match(r"^[A-Za-z]", rest):
            return None
        return num, f"{num} {rest}".strip()

    m2 = _NAMED_HEADING_RE.match(line)
    if m2:
        return m2.group(1), line.strip()

    return None


def _clean_lines(lines: list[str]) -> str:
    joined = ""
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if joined.endswith("-") and s and s[0].islower():
            joined = joined[:-1] + s
        elif joined:
            joined = f"{joined} {s}"
        else:
            joined = s
    return re.sub(r"\s+", " ", joined).strip()


def _load_pdf(path: Path, sidecar: dict | None = None) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = [
        (idx + 1, (page.extract_text() or ""))
        for idx, page in enumerate(reader.pages)
    ]
    first_pages_text = "\n".join(text for _, text in pages[:3])
    info = _infer_pdf_metadata(path, reader, first_pages_text, sidecar=sidecar)

    sections: list[tuple[str, int, list[str]]] = []
    cur_section = "1"
    cur_page = 1
    cur_lines: list[str] = []

    for page_num, page_text in pages:
        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line or _BOILERPLATE_RE.match(line):
                continue
            heading = _match_heading(line)
            if heading:
                if cur_lines:
                    sections.append((cur_section, cur_page, cur_lines))
                cur_section, normalized_line = heading
                cur_page = page_num
                cur_lines = [normalized_line]
            else:
                if not cur_lines:
                    cur_page = page_num
                cur_lines.append(line)

    if cur_lines:
        sections.append((cur_section, cur_page, cur_lines))

    docs: list[Document] = []
    doc_idx = 0
    for sec_num, start_page, lines in sections:
        body = _clean_lines(lines)
        if len(body) < 15:
            continue
        for chunk in chunk_text(body, size=900, overlap=120):
            doc_idx += 1
            docs.append(Document(
                id=f"{info['id']}-{doc_idx}",
                text=chunk,
                metadata={
                    "guideline": info["guideline"],
                    "section": sec_num,
                    "section_number": sec_num,
                    "page": start_page,
                    "source": info["source_url"],
                    "source_url": info["source_url"],
                    "published_date": info["published_date"],
                },
            ))
    return docs


def _load_sidecars(directory: Path) -> dict[str, dict]:
    manifest = directory / "metadata.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Failed to parse %s: %s", manifest, exc)
    return {}


def _load_dir(directory: Path) -> list[Document]:
    docs: list[Document] = []
    sidecars = _load_sidecars(directory)
    for path in sorted(directory.glob("*.md")):
        docs.extend(_load_markdown(path))
    for path in sorted(directory.glob("*.pdf")):
        meta_file = path.with_suffix(".meta.json")
        sidecar = sidecars.get(path.name) or sidecars.get(path.stem) or {}
        if not sidecar and meta_file.exists():
            try:
                sidecar = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                sidecar = {}
        docs.extend(_load_pdf(path, sidecar=sidecar))
    return docs


def load_guidelines(data_dir: Path | None = None) -> list[Document]:
    if data_dir is not None:
        return _load_dir(Path(data_dir))

    ingest_dir = env("INGEST_DIR")
    if ingest_dir:
        target = Path(ingest_dir)
        if not target.is_absolute() and not target.exists():
            target = REPO_ROOT / ingest_dir
        if target.exists():
            docs = _load_dir(target)
            if docs:
                return docs
            log.warning("INGEST_DIR=%s contains no markdown or PDF guidelines; falling back to demo summaries", target)
        else:
            log.warning("INGEST_DIR=%s does not exist; falling back to demo summaries", target)

    return _load_dir(DATA_DIR)
