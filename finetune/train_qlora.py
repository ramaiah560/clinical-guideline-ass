"""QLoRA supervised fine-tuning (4-bit base + LoRA adapters) with TRL.

    pip install -r finetune/requirements.txt
    python finetune/train_qlora.py --config finetune/configs/qlora.yaml

Runs on a single 16 GB GPU (Colab T4 / Kaggle) for 7-8B models.
The adapter is saved to outputs/<run_name>/adapter and can be pushed to the HF Hub.
"""
import argparse

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="finetune/configs/qlora.yaml")
cfg = yaml.safe_load(open(parser.parse_args().config))

bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if bf16 else torch.float16

tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    cfg["base_model"],
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype
    ),
    device_map="auto",
    torch_dtype=compute_dtype,
)

lora = LoraConfig(
    r=cfg["lora"]["r"], lora_alpha=cfg["lora"]["alpha"], lora_dropout=cfg["lora"]["dropout"],
    target_modules=cfg["lora"]["target_modules"], task_type="CAUSAL_LM",
)

data = load_dataset("json", data_files={"train": cfg["train_file"], "validation": cfg["val_file"]})

args = SFTConfig(
    output_dir=f"outputs/{cfg['run_name']}",
    num_train_epochs=cfg["epochs"],
    per_device_train_batch_size=cfg["batch_size"],
    gradient_accumulation_steps=cfg["grad_accum"],
    learning_rate=cfg["learning_rate"],
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=cfg["eval_steps"],
    save_steps=cfg["eval_steps"],
    max_length=cfg["max_seq_len"],      # older TRL versions call this max_seq_length
    gradient_checkpointing=True,
    bf16=bf16,
    fp16=not bf16,
    report_to=cfg.get("report_to", "none"),
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=data["train"],
    eval_dataset=data["validation"],
    peft_config=lora,
    processing_class=tokenizer,
)
trainer.train()
trainer.model.save_pretrained(f"outputs/{cfg['run_name']}/adapter")
tokenizer.save_pretrained(f"outputs/{cfg['run_name']}/adapter")
print(trainer.evaluate())
if cfg.get("push_to_hub"):
    trainer.model.push_to_hub(cfg["push_to_hub"])
