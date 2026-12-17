#!/usr/bin/env python3
"""重建·第1步：下载 Mixtral-8x7B AWQ → artifacts/source_weights，整理 artifacts/source_metadata。

选用 TheBloke/Mixtral-8x7B-v0.1-AWQ（group_size=128, 4-bit, zero_point）——单 expert 打包后
恰为 91,521,024 字节，与原项目一致。若原项目用的是 Instruct 版，load 时序特性相同（同维度/同量化），
仅生成文本不同，对本研究（加载时序）无影响。

用法： .venv/bin/python build_artifacts/01_download.py
"""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "source_weights"
META = ROOT / "artifacts" / "source_metadata"
REPO = "TheBloke/Mixtral-8x7B-v0.1-AWQ"

META_FILES = ["config.json", "generation_config.json", "model.safetensors.index.json",
              "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
              "special_tokens_map.json"]


def main():
    SRC.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    print(f"downloading {REPO} -> {SRC} ...", flush=True)
    snapshot_download(REPO, local_dir=str(SRC),
                      allow_patterns=["*.safetensors", "*.json", "tokenizer*", "*.model"])

    # 单文件 checkpoint 没有 index.json → 自己生成（runtime 强制要求 model.safetensors.index.json）
    idx = SRC / "model.safetensors.index.json"
    if not idx.exists():
        print("index.json 缺失，按 safetensors 的 key 生成 ...", flush=True)
        weight_map = {}
        for sf in sorted(SRC.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    weight_map[k] = sf.name
        idx.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
        print(f"  写出 {idx}（{len(weight_map)} 个张量）", flush=True)

    # 把小文件（config/tokenizer/index）复制到 source_metadata
    for name in META_FILES:
        f = SRC / name
        if f.exists():
            shutil.copy2(f, META / name)
    print("metadata 就位：", sorted(p.name for p in META.iterdir()), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
