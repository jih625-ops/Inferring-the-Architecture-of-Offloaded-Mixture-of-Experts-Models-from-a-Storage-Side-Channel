#!/usr/bin/env python3
"""把 DeepSeek-MoE-16B 的 expert 权重重排成 NVMe 卸载格式（bf16）。
每个 MoE 层：64 routed expert + 1 shared_experts 模块（intermediate=2816=2×routed → 2× 大小）。
前 first_k_dense_replace 层是 dense（无 experts，不打包）。
用法： .venv/bin/python crossmodel/exp4_deepseek/src/pack_deepseek.py
"""
from __future__ import annotations
import json
from pathlib import Path
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SRC = EXP / "model_src"
STORE = EXP / "expert_store_deepseek"
ALIGN = 4096
CFG = json.loads((SRC / "config.json").read_text())
NL = CFG["num_hidden_layers"]
NE = CFG["n_routed_experts"]
DENSE = CFG.get("first_k_dense_replace", 0)
PARTS = ["gate_proj", "up_proj", "down_proj"]


def open_shards():
    idx = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    h = {}
    def get(name):
        s = idx[name]
        if s not in h:
            h[s] = safe_open(SRC / s, framework="pt", device="cpu")
        return h[s].get_tensor(name)
    return get


def pack(get, prefix):
    blobs, layout, off = [], {}, 0
    for part in PARTS:
        t = get(f"{prefix}.{part}.weight").to(torch.bfloat16).contiguous()
        b = t.view(torch.int16).numpy().tobytes()
        layout[part] = {"offset": off, "nbytes": len(b), "shape": list(t.shape)}
        blobs.append(b); off += len(b)
    raw = b"".join(blobs)
    pad = (-len(raw)) % ALIGN
    return raw + b"\x00" * pad, {"tensors": layout, "file_bytes": len(raw) + pad}


def main():
    get = open_shards()
    STORE.mkdir(parents=True, exist_ok=True)
    manifest = {"model": "deepseek-moe-16b-base", "dtype": "bfloat16",
                "num_layers": NL, "num_experts": NE, "first_k_dense_replace": DENSE, "layers": {}}
    for L in range(NL):
        if L < DENSE:
            manifest["layers"][L] = {"dense": True}
            print(f"layer {L:02d}: dense (no experts)", flush=True)
            continue
        ldir = STORE / f"layer_{L:02d}"; ldir.mkdir(exist_ok=True)
        rl = None
        for j in range(NE):
            raw, rl = pack(get, f"model.layers.{L}.mlp.experts.{j}")
            (ldir / f"expert_{j:02d}.bin").write_bytes(raw)
        sraw, sl = pack(get, f"model.layers.{L}.mlp.shared_experts")
        (ldir / "shared.bin").write_bytes(sraw)
        manifest["layers"][L] = {"routed": rl, "shared": sl}
        print(f"layer {L:02d}: {NE} routed ({rl['file_bytes']//1024}KB) + shared ({sl['file_bytes']//1024}KB)", flush=True)
    (STORE / "layout.json").write_text(json.dumps(manifest, indent=1))
    print(f"saved -> {STORE}")


if __name__ == "__main__":
    main()
