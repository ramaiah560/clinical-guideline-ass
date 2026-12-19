# Model Comparison: Base vs Fine-Tuned (Self-RAG)

Golden dataset: `C:/Mekala/clinical-guideline-assistant/clinical-guideline-assistant/evals/golden.jsonl` (`n=8`)

| Variant | Model | Endpoint | Status | answer_contains | citation_hit | groundedness | avg_latency_ms | avg_output_tokens |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Offline Baseline | `extractive-fallback` | `offline` | offline | 1.000 | 1.000 | 1.000 | 19.9 | 0.0 |
| Base | `qwen2.5:7b-instruct` | `http://localhost:11434/v1` | unavailable (unreachable (ConnectError: [WinError 10061] No connection could be made because the target machine actively refused it)) | — | — | — | — | — |
| Tuned (QLoRA) | `medquad` | `http://localhost:8010/v1` | unavailable (unreachable (ConnectError: [WinError 10061] No connection could be made because the target machine actively refused it)) | — | — | — | — | — |

> **Note:** One or both OpenAI-compatible endpoints were not reachable during this run.
> Start Ollama (`ollama pull qwen2.5:7b-instruct`) and/or vLLM with the MedQuAD LoRA adapter
> (`vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora --lora-modules medquad=outputs/qwen2.5-7b-medquad-qlora/adapter`),
> then re-run `make compare`.
