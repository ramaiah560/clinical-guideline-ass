"""Turn MedQuAD (Hugging Face) into chat-format train/val JSONL.

    pip install datasets
    python finetune/prepare_medquad.py --limit 5000
"""
import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

SYSTEM = "You are a careful medical information assistant. Answer factually and concisely. You do not diagnose or prescribe."

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="keivalya/MedQuad-MedicalQnADataset")
parser.add_argument("--limit", type=int, default=5000)
parser.add_argument("--out", default="data/medquad")
args = parser.parse_args()

rows = load_dataset(args.dataset, split="train")
records = []
for r in rows:
    q, a = (r.get("Question") or "").strip(), (r.get("Answer") or "").strip()
    if 20 < len(a) < 2500 and q:
        records.append({"messages": [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": q},
                                     {"role": "assistant", "content": a}]})
random.Random(42).shuffle(records)
records = records[: args.limit]
split = int(len(records) * 0.95)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for name, part in [("train", records[:split]), ("val", records[split:])]:
    with open(out / f"{name}.jsonl", "w") as f:
        for rec in part:
            f.write(json.dumps(rec) + "\n")
print(f"wrote {split} train and {len(records) - split} val examples to {out}")
