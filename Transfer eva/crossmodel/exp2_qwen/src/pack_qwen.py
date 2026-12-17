#!/usr/bin/env python3
"""把 Qwen1.5-MoE-A2.7B 的 expert 权重重排成 NVMe 卸载格式（bf16，无量化）。

每层：60 个 routed expert + 1 个 shared expert。每个 expert 文件 = [gate_proj; up_proj; down_proj]
的原始 bf16 字节顺序拼接，页对齐(4096)填充以支持 O_DIRECT。routed expert 同构(~17MB)，
shared expert 更大(~69MB)。写 layout.json 记录每个 tensor 的 offset/shape。

用法： .venv/bin/python crossmodel/exp2_qwen/src/pack_qwen.py
输出： crossmodel/exp2_qwen/expert_store_qwen/layer_XX/{expert_JJ.bin, shared.bin} + layout.json
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path

import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SRC = EXP / "model_src"
STORE = EXP / "expert_store_qwen"
ALIGN = 4096

CFG = json.loads((SRC / "config.json").read_text())
NL = CFG["num_hidden_layers"]
NE = CFG["num_experts"]
PARTS = ["gate_proj", "up_proj", "down_proj"]


def open_shards():
    idx = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}
    def get(name):
        shard = idx[name]
        if shard not in handles:
            handles[shard] = safe_open(SRC / shard, framework="pt", device="cpu")
        return handles[shard].get_tensor(name)
    return get


def pack_expert(get, prefix):
    """返回 (bytes, layout_dict)。prefix 如 'model.layers.0.mlp.experts.3'"""
    blobs, layout, off = [], {}, 0
    for part in PARTS:
        t = get(f"{prefix}.{part}.weight").to(torch.bfloat16).contiguous()
        # numpy 无 bf16：按 int16 视图取原始字节（2 字节逐位一致）
        b = t.view(torch.int16).numpy().tobytes()
        layout[part] = {"offset": off, "nbytes": len(b), "shape": list(t.shape)}
        blobs.append(b); off += len(b)
    raw = b"".join(blobs)
    pad = (-len(raw)) % ALIGN
    return raw + b"\x00" * pad, {"tensors": layout, "real_bytes": len(raw),
                                 "file_bytes": len(raw) + pad}


def main():
    get = open_shards()
    STORE.mkdir(parents=True, exist_ok=True)
    manifest = {"model": "Qwen1.5-MoE-A2.7B", "dtype": "bfloat16",
                "num_layers": NL, "num_experts": NE, "layers": {}}
    for L in range(NL):
        ldir = STORE / f"layer_{L:02d}"
        ldir.mkdir(exist_ok=True)
        routed_layout = None
        for j in range(NE):
            raw, lay = pack_expert(get, f"model.layers.{L}.mlp.experts.{j}")
            (ldir / f"expert_{j:02d}.bin").write_bytes(raw)
            routed_layout = lay
        sraw, slay = pack_expert(get, f"model.layers.{L}.mlp.shared_expert")
        (ldir / "shared.bin").write_bytes(sraw)
        manifest["layers"][L] = {"routed": routed_layout, "shared": slay}
        print(f"layer {L:02d}: 60 routed ({routed_layout['file_bytes']//1024}KB each) "
              f"+ shared ({slay['file_bytes']//1024}KB)", flush=True)
    (STORE / "layout.json").write_text(json.dumps(manifest, indent=1))
    print(f"\nrouted expert bytes = {manifest['layers'][0]['routed']['file_bytes']}")
    print(f"shared expert bytes = {manifest['layers'][0]['shared']['file_bytes']}")
    print(f"saved -> {STORE}")


if __name__ == "__main__":
    main()
