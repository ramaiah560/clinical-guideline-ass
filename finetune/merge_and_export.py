"""Merge the LoRA adapter into the base model for serving.

    python finetune/merge_and_export.py --base Qwen/Qwen2.5-7B-Instruct \
        --adapter outputs/qwen2.5-7b-medquad-qlora/adapter --out outputs/merged

Serve options:
  vLLM (GPU, no merge needed):
    vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora --lora-modules medquad=outputs/.../adapter
  Ollama (CPU or GPU): convert the merged model to GGUF with llama.cpp, then
    python llama.cpp/convert_hf_to_gguf.py outputs/merged --outfile medquad.gguf --outtype q8_0
    ollama create medquad -f serving/Modelfile
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--adapter", required=True)
p.add_argument("--out", default="outputs/merged")
a = p.parse_args()

base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16, device_map="auto")
merged = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
merged.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.adapter).save_pretrained(a.out)
print("merged model saved to", a.out)
