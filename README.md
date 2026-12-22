# Private Clinical Guideline Assistant

A privacy-first clinical guideline Q&A assistant built with **LangGraph Self-RAG**, **hybrid retrieval**, **PHI redaction**, and **local LLM serving** (Ollama / vLLM) so sensitive text never leaves the host. It runs completely **offline with zero API keys** using deterministic extractive fallbacks, and switches seamlessly to local or hosted OpenAI-compatible models when configured.

> **Scope & Safety:** Decision support with citations only. It refuses to diagnose a specific patient, prescribe, or recommend an individual dose, and logs only redacted input.

## Key Features

- **Self-RAG Pipeline (`clinical_agent/graph.py`)** — Redacts PHI, checks clinical scope, skips retrieval for small talk, performs hybrid retrieval, grades passages for relevance, compresses context to preserve key sentences within 1,200 chars, generates cited answers, critiques groundedness/relevance, and rewrites weak queries (up to 2 attempts; expands clinical abbreviations offline).
- **PHI Redaction & Scope Guardrails (`clinical_agent/safety.py`)** — Regex redactor enabled by default (emails, MRNs, DOBs, phone numbers incl. spaced Indian formats, titled names, Aadhaar/PAN/IFSC, card numbers). Optional **Microsoft Presidio** NER backend (`PHI_ENGINE=presidio`) with automatic regex fallback.
- **Markdown & PDF Guideline Ingestion (`clinical_agent/ingest.py`)** — Ships with paraphrased demo summaries modeled on NICE NG136 (hypertension), NICE NG28 (type 2 diabetes), and WHO hand hygiene. Point `INGEST_DIR` at your own PDF/Markdown directory to parse section headings, filter boilerplate, chunk text, and attach metadata via `metadata.json` or `.meta.json` sidecars.
- **Hybrid Retrieval (`agentkit/rag.py`)** — BM25 (`rank-bm25`) fused with optional dense embeddings (`sentence-transformers` via `EMBEDDING_MODEL`) using Reciprocal Rank Fusion (RRF). Offline, fuses BM25 with query-term coverage.
- **Interactive Web UI & JWT/RBAC API (`clinical_agent/api.py`, `clinical_agent/static/`)** — FastAPI backend with a browser UI featuring demo JWT login, role switching (`clinician` vs. `viewer` to test `403` RBAC), live status pills, quick test cases, guideline browser, and a citation inspection modal.
- **Local Serving & QLoRA Fine-Tuning (`finetune/`, `serving/Modelfile`)** — End-to-end scripts to verify a CUDA GPU, prepare the Hugging Face MedQuAD dataset, fine-tune `Qwen/Qwen2.5-7B-Instruct` with 4-bit QLoRA (TRL/PEFT/bitsandbytes), merge and export to GGUF for Ollama, or serve the LoRA adapter directly via vLLM.
- **Agent2Agent (A2A) Server (`clinical_agent/a2a_server.py`)** — Exposes `GET /.well-known/agent.json` and JSON-RPC `POST /a2a` (`message/send`, `message/stream`, `tasks/get`, `tasks/cancel`) with optional `A2A_AUTH=oauth2` or `A2A_SHARED_TOKEN`.
- **Evaluation & Observability (`evals/`, `agentkit/observability.py`)** — Golden-set scoring (`run_evals.py`), base-vs-tuned endpoint benchmarking (`compare_models.py`), optional RAGAS evaluation (`ragas_eval.py`), and per-node/LLM span tracing with optional OpenTelemetry OTLP export.

## Architecture

```mermaid
flowchart TB
    Q[Question] --> R[PHI redaction] --> S[Scope guard] --> D{Retrieve?}
    D -->|no: small talk| F[Finalize]
    D -->|yes| RT[Hybrid retrieve<br/>BM25 + optional dense RRF] --> G[Grade relevance]
    G -->|none kept, attempts < 2| RW[Rewrite query] --> RT
    G -->|kept or max attempts| C[Compress context]
    C -->|out of scope| F
    C -->|in scope| GEN[Generate answer + citations<br/>Local LLM / offline fallback]
    GEN --> CR{Critique:<br/>grounded >= 0.7 &<br/>relevant >= 0.25?}
    CR -->|weak, attempts < 2| RW
    CR -->|ok or max attempts| F[Answer + citations + safety notice]
```

## Quick Start

### Offline mode (no API keys or GPU required)

```bash
pip install -r requirements.txt
uvicorn clinical_agent.api:app --reload --port 8003
```

Open `http://localhost:8003` for the web UI, or `http://localhost:8003/docs` for Swagger UI.

Or call the API directly:

```bash
TOKEN=$(curl -s -X POST localhost:8003/auth/token \
  -H 'content-type: application/json' \
  -d '{"username":"dr1","roles":["clinician"]}' | jq -r .access_token)

curl -s -X POST localhost:8003/ask \
  -H "Authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' \
  -d '{"question":"What HbA1c target applies for adults managed by diet?"}' | jq
```

### Local LLM via Ollama (recommended for privacy)

```bash
ollama pull qwen2.5:7b-instruct
export OLLAMA_ENABLED=1 LLM_PROVIDERS=ollama
```

### Docker Compose

- **CPU (`api` + `a2a` + `ollama`):** `docker compose up --build` (API on `:8003`, A2A on `:9003`)
- **GPU (adds `vllm` with LoRA adapter on `:8010`):** `docker compose --profile gpu up`

### A2A Agent Server

```bash
uvicorn clinical_agent.a2a_server:app --port 9003
curl http://localhost:9003/.well-known/agent.json
```

## Fine-Tuning (Colab / Kaggle GPU)

```bash
pip install -r finetune/requirements.txt
python finetune/verify_gpu.py                       # writes finetune/gpu_report.json
python finetune/prepare_medquad.py --limit 5000     # MedQuAD train/val JSONL
python finetune/train_qlora.py --config finetune/configs/qlora.yaml
```

Serve the adapter with vLLM:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora \
  --lora-modules medquad=outputs/qwen2.5-7b-medquad-qlora/adapter
```

Or merge (`finetune/merge_and_export.py`), convert to GGUF, and load into Ollama with `serving/Modelfile`.

## Testing & Evaluation

```bash
make lint      # ruff check .
make test      # pytest (offline, 21 tests across agent, agentkit, and A2A)
make evals     # golden-set evaluation (evals/golden.jsonl, n=8)
make compare   # offline baseline vs. base Ollama vs. tuned vLLM -> evals/model_comparison.md
python evals/ragas_eval.py  # optional RAGAS metrics (requires ragas + Groq/Gemini key)
```

Recorded offline baseline (`evals/model_comparison.md`, `n=8`):

| Variant | Model | answer_contains | citation_hit | groundedness | avg_latency_ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Offline Baseline | `extractive-fallback` | 1.000 | 1.000 | 1.000 | 19.9 |

*(Base and QLoRA-tuned live endpoint rows are populated when Ollama/vLLM endpoints are running during `make compare`.)*

CI (`.github/workflows/ci.yml`) runs `ruff`, `pytest`, `evals/run_evals.py` in offline mode, and builds the Docker image.

## Repository Layout

```text
clinical_agent/     Self-RAG graph, PDF/MD ingestion, PHI/scope safety, FastAPI API, A2A server, web UI
agentkit/           Vendored shared library (LLM router, hybrid RAG, JWT/RBAC/PII, tools, memory, A2A, tracing, evals)
data/guidelines/    Paraphrased demo summaries (HTN, T2DM, hand hygiene)
evals/              Golden dataset, eval runner, base-vs-tuned comparison, RAGAS script & saved outputs
finetune/           GPU check, MedQuAD prep, QLoRA trainer, LoRA merge/export, Colab notebook, YAML config
serving/            Ollama Modelfile for GGUF deployment
tests/              Offline pytest suite (agent, agentkit, A2A server)
```

## Data Disclaimer

The files in `data/guidelines/` are short paraphrased demo summaries modeled after NICE NG136, NICE NG28, and the WHO Hand Hygiene Guidelines. Replace them with published source guidelines before any non-demo use, and never submit real patient data.
