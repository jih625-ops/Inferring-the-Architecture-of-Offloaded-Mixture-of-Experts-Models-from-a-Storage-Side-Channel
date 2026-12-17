#!/usr/bin/env python3
"""模板·第1步：下载目标 MoE 的权重到 model_src/。

用法： .venv/bin/python expN_yourmodel/src/download_model.py
"""
from pathlib import Path
from huggingface_hub import snapshot_download   # 见 ../Expert_profiling/requirements.txt

REPO = "Qwen/Qwen1.5-MoE-A2.7B"                  # TODO 换成目标模型
OUT = Path(__file__).resolve().parents[1] / "model_src"

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    snapshot_download(REPO, local_dir=str(OUT),
                      allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    print(f"downloaded {REPO} -> {OUT}")
