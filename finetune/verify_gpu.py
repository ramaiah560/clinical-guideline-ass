"""Verify the GPU runtime before fine-tuning. Saves finetune/gpu_report.json.

    python finetune/verify_gpu.py        # run on Colab / Kaggle / a cloud GPU
"""
import json
import platform
import time
from pathlib import Path

import torch

report = {"python": platform.python_version(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}

if torch.cuda.is_available():
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    report.update(gpu=props.name, vram_gb=round(props.total_memory / 1e9, 1), cuda=torch.version.cuda,
                  bf16=torch.cuda.is_bf16_supported())
    a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    secs = time.perf_counter() - start
    report["fp16_tflops"] = round(20 * 2 * 4096**3 / secs / 1e12, 1)
    try:
        import bitsandbytes  # noqa: F401

        report["bitsandbytes"] = True
    except ImportError:
        report["bitsandbytes"] = False
    report["fits_7b_qlora"] = report["vram_gb"] >= 12
else:
    report["note"] = "No CUDA GPU. Use Colab (Runtime > Change runtime type > T4 GPU) or Kaggle (GPU T4 x2)."

Path("finetune/gpu_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
