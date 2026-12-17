#!/usr/bin/env python3
"""② 把 GraniteMoe 的 expert 权重重排成 NVMe 卸载格式（bf16）。

GraniteMoe 的 expert 是**批量 3D 张量**（与 Mixtral/DeepSeek 的 per-expert 子模块不同）：
  block_sparse_moe.input_linear.weight  : [E, 2*inter, hidden]   (gate_up 融合)
  block_sparse_moe.output_linear.weight : [E, hidden, inter]     (down)
每个 expert = input_linear[e] + output_linear[e]，切片后各自成 .bin（三矩阵等价字节数）。
全部层均为 MoE，无 shared（由 state_dict 自动判定，不假设）。
枚举 expert 数/层数取自 state_dict（与其它实验一致）；架构**推断**只用时序，不用这些标签。
用法： .venv/bin/python crossmodel/exp5_granite/src/pack_granite.py
"""
from __future__ import annotations
import json, re
from pathlib import Path
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SRC = EXP / "model_src"
STORE = EXP / "expert_store_granite"
ALIGN = 4096
IN_KEY = "block_sparse_moe.input_linear.weight"    # [E, 2*inter, hidden]
OUT_KEY = "block_sparse_moe.output_linear.weight"  # [E, hidden, inter]


def open_shards():
    idx = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    h = {}
    def get(name):
        s = idx[name]
        if s not in h:
            h[s] = safe_open(SRC / s, framework="pt", device="cpu")
        return h[s].get_tensor(name)
    return get, idx


def moe_layers(idx):
    ls = set()
    for k in idx:
        m = re.match(r"model\.layers\.(\d+)\." + re.escape(IN_KEY), k)
        if m:
            ls.add(int(m.group(1)))
    return sorted(ls)


def blob_of(t):
    t = t.to(torch.bfloat16).contiguous()
    return t.view(torch.int16).numpy().tobytes(), list(t.shape)


def pack_expert(inp_e, out_e):
    """一个 expert: gate_up(input_linear[e]) 后接 down(output_linear[e])。"""
    layout, blobs, off = {}, [], 0
    for part, t in (("gate_up", inp_e), ("down", out_e)):
        b, shp = blob_of(t)
        layout[part] = {"offset": off, "nbytes": len(b), "shape": shp}
        blobs.append(b); off += len(b)
    raw = b"".join(blobs)
    pad = (-len(raw)) % ALIGN
    return raw + b"\x00" * pad, {"tensors": layout, "file_bytes": len(raw) + pad}


def main():
    get, idx = open_shards()
    Ls = moe_layers(idx)
    STORE.mkdir(parents=True, exist_ok=True)
    # 读一层拿 E
    probe = get(f"model.layers.{Ls[0]}.{IN_KEY}")
    E = probe.shape[0]
    NL = max(Ls) + 1
    manifest = {"model": "granite-3.0-3b-a800m-base", "dtype": "bfloat16",
                "num_layers": NL, "num_moe_layers": len(Ls), "num_experts": E,
                "has_shared": False, "moe_layer_indices": Ls, "layers": {}}
    for L in Ls:
        inp = get(f"model.layers.{L}.{IN_KEY}")    # [E,2inter,hidden]
        out = get(f"model.layers.{L}.{OUT_KEY}")   # [E,hidden,inter]
        ldir = STORE / f"layer_{L:02d}"; ldir.mkdir(exist_ok=True)
        rl = None
        for e in range(E):
            raw, rl = pack_expert(inp[e], out[e])
            (ldir / f"expert_{e:02d}.bin").write_bytes(raw)
        manifest["layers"][L] = {"routed": rl}
        print(f"layer {L:02d}: {E} routed ({rl['file_bytes']//1024}KB each)", flush=True)
    (STORE / "layout.json").write_text(json.dumps(manifest, indent=1))
    print(f"saved -> {STORE}  (layers={NL}, experts/layer={E})")


if __name__ == "__main__":
    main()
