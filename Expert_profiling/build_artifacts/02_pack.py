#!/usr/bin/env python3
"""重建·第2步：把 AWQ checkpoint 里的 expert 权重重打包成 runtime 期望的 expert_store。

产物（mixtral_runtime.py 读的就是这些）：
  artifacts/expert_store/layer_{L:02d}/expert_{e:02d}.bin   （32×8 个，每个 file_bytes 字节）
  artifacts/expert_store/expert_layout.json                 {"file_bytes": N, "tensors": {...}}

每个 .bin = 把该 (layer,expert) 的 9 个量化张量
  w1/w2/w3 × {qweight(int32), qzeros(int32), scales(float16)}
按字节顺序拼成一整块；layout 记录每个张量在块内的 {offset, nbytes, dtype, shape}，
与 awq.packed_view(raw, layout, "w1.qweight") 的读法完全对齐。

用法： .venv/bin/python build_artifacts/02_pack.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "source_weights"
META = ROOT / "artifacts" / "source_metadata"
STORE = ROOT / "artifacts" / "expert_store"

N_LAYERS, N_EXPERTS = 32, 8
PROJ = ["w1", "w2", "w3"]
PARTS = ["qweight", "qzeros", "scales"]          # dtype: int32, int32, float16
DTYPE_NAME = {torch.int32: "int32", torch.float16: "float16"}


def ckpt_name(L, e, proj, part):
    return f"model.layers.{L}.block_sparse_moe.experts.{e}.{proj}.{part}"


def main():
    index = json.loads((META / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted(set(index.values()))
    handles = {s: safe_open(str(SRC / s), framework="pt", device="cpu") for s in shards}

    layout = None          # 所有 expert 共用一份（形状一致）
    file_bytes = None
    STORE.mkdir(parents=True, exist_ok=True)

    for L in range(N_LAYERS):
        (STORE / f"layer_{L:02d}").mkdir(exist_ok=True)
        for e in range(N_EXPERTS):
            spec, chunks, offset = {}, [], 0
            for proj in PROJ:
                for part in PARTS:
                    name = ckpt_name(L, e, proj, part)
                    if name not in index:
                        sys.exit(f"张量缺失：{name}（检查仓库 expert 命名是否为 w1/w2/w3）")
                    t = handles[index[name]].get_tensor(name).contiguous().cpu()
                    if offset % 4:                                  # 对齐到 4 字节（int32 要求）
                        pad = 4 - (offset % 4); chunks.append(b"\x00" * pad); offset += pad
                    b = t.numpy().tobytes()
                    spec[f"{proj}.{part}"] = {"offset": offset, "nbytes": len(b),
                                              "dtype": DTYPE_NAME[t.dtype], "shape": list(t.shape)}
                    chunks.append(b); offset += len(b)
            buf = b"".join(chunks)

            if layout is None:
                layout, file_bytes = spec, len(buf)
            elif spec != layout or len(buf) != file_bytes:
                sys.exit(f"L{L}_E{e} 布局与首个 expert 不一致（形状应全同）")

            (STORE / f"layer_{L:02d}" / f"expert_{e:02d}.bin").write_bytes(buf)
        print(f"  layer {L:02d} 完成（8 experts）", flush=True)

    (STORE / "expert_layout.json").write_text(
        json.dumps({"file_bytes": file_bytes, "tensors": layout}, indent=2))
    print(f"DONE  file_bytes={file_bytes}  (期望 91521024)  -> {STORE}", flush=True)


if __name__ == "__main__":
    main()
