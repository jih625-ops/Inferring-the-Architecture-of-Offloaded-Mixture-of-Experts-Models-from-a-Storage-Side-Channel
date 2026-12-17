#!/usr/bin/env python3
"""① 下载盲测模型权重到 HF 缓存。盲测纪律：下载即可，推断完成前不打开 config.json。"""
from huggingface_hub import snapshot_download

MODEL = "ibm-granite/granite-3.0-3b-a800m-base"

path = snapshot_download(
    MODEL,
    allow_patterns=["*.safetensors", "*.json", "tokenizer*", "*.model"],
)
print("DOWNLOADED_TO", path)
