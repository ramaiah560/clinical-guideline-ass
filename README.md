# Private Clinical Guideline Assistant

> Part of an Agentic AI portfolio. Shared building blocks live in `agentkit/` (vendored here, so this repo stands alone). Every agent runs **without API keys** in offline mode; add a free Groq / Gemini key or a local Ollama model to switch on the LLM.

A guideline Q&A assistant for clinicians that runs on a **local, fine-tuned model**, so patient data never leaves the server. **Self-RAG** decides when to retrieve, grades and compresses the passages, critiques its own answer for groundedness, and rewrites the query when the evidence is weak.

Scope: decision support with citations. It refuses to diagnose a specific patient or pick a dose.

```mermaid
flowchart TB
    Q[Question] --> R[PHI redaction] --> S[Scope guard] --> D{Retrieve?}
    D -->|no| F[Finalize]
    D -->|yes| RT[Hybrid retrieve] --> G[Grade] --> C[Compress]
    G -->|nothing relevant| RW[Rewrite query] --> RT
    C --> GEN[Local LLM<br/>QLoRA adapter] --> CR{Critique:<br/>grounded? relevant?}
    CR -->|weak, max 2| RW
    CR -->|ok| F[Answer + citations + safety notice]
```

## What it demonstrates

| Roadmap item | Where |
| --- | --- |
| Self-RAG, query rewriting, corrective loop | `clinical_agent/graph.py` |
| Context compression | `graph.compress` (sentence-level extraction) |
| Local LLM deployment | Ollama / vLLM via `OLLAMA_ENABLED=1` (OpenAI-compatible) |
| QLoRA fine-tuning + adapter export | `finetune/train_qlora.py`, `merge_and_export.py` |
| GPU runtime verification | `finetune/verify_gpu.py` → `gpu_report.json` |
| PHI redaction, guardrails, no PHI in logs | `clinical_agent/safety.py`, `api.py` |
| Golden dataset evaluation | `evals/run_evals.py` (answer, citation hit, groundedness) |

## Run it

```bash
pip install -r requirements.txt
uvicorn clinical_agent.api:app --reload --port 8003
TOKEN=$(curl -s -X POST localhost:8003/auth/token -H 'content-type: application/json' -d '{"username":"dr1","roles":["clinician"]}' | jq -r .access_token)
curl -s -X POST localhost:8003/ask -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"question":"What HbA1c target applies for adults managed by diet?"}' | jq
```

**Use a local model (recommended for this project):**

```bash
ollama pull qwen2.5:7b-instruct
export OLLAMA_ENABLED=1 LLM_PROVIDERS=ollama   # never send PHI to a hosted API
```

## Fine-tune and serve your own model (Colab / Kaggle GPU)

```bash
pip install -r finetune/requirements.txt
python finetune/verify_gpu.py                       # save the report: it proves the GPU run
python finetune/prepare_medquad.py --limit 5000     # MedQuAD from Hugging Face
python finetune/train_qlora.py --config finetune/configs/qlora.yaml
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora --lora-modules medquad=outputs/qwen2.5-7b-medquad-qlora/adapter
```

Then point `OLLAMA_BASE_URL` at the vLLM server (`http://localhost:8000/v1`) with `OLLAMA_MODEL=medquad`. Run `evals/run_evals.py` with the base model and with the adapter. **That before/after table is the headline result for this project.**

## Expose as an A2A agent

```bash
uvicorn clinical_agent.a2a_server:app --port 9003
curl localhost:9003/.well-known/agent.json     # Agent Card
```

The `enterprise-agent-hub` repo discovers this agent at `http://localhost:9003` (its `agents.local.yaml`).

## Tests and evals

```bash
pytest
python evals/run_evals.py
```

Offline baseline (extractive answers): answer_contains 0.875 · citation_hit 1.0 · grounded 1.0. The one miss (hand-hygiene "five moments") is a compression error, which makes it a good first thing to improve.

## Data

The three files in `data/guidelines/` are **short paraphrased demo summaries** in the style of NICE NG136, NICE NG28 and the WHO hand-hygiene guideline. Replace them with the published documents and verify every statement against the source. Use Synthea for synthetic patient records. Never use real patient data.

## Repo layout

```text
clinical_agent/        the agent (graph, tools, API, A2A server)
agentkit/           shared library: LLM router, tools, security, memory, RAG, A2A, tracing, evals
tests/              pytest (offline, no keys needed)
Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml, .env.example
```
