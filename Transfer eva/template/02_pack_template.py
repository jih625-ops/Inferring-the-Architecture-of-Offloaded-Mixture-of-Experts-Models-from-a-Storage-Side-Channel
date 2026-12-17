#!/usr/bin/env python3
"""模板·第2步：把每个 expert 的权重从 safetensors 拆出来、重打包成独立文件铺到 NVMe。

目的：让 runtime 能按 (layer,expert) 单独 mmap/读一个 expert，且所有 routed expert 文件等大、
物理连续，便于冷加载与带宽标定。产出 expert_store/ + layout.json。

layout.json 每条： {"layer": L, "expert": e, "path": "L{L}_E{e}.bin", "bytes": N, "kind": "routed|shared"}
其中 bytes 就是第5步要由 时长×带宽 反推的 expert 大小。

用法： .venv/bin/python expN_yourmodel/src/pack_model.py
"""
from __future__ import annotations
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
MODEL_SRC = EXP / "model_src"
STORE = EXP / "expert_store"

# TODO 实现（参考 exp2_qwen/src/pack_qwen.py 等）：
#   1. 读 model_src/model.safetensors.index.json，定位每层每个 expert 的张量名
#      （routed experts；若有 shared expert，单独标 kind="shared"）
#   2. 逐 (layer,expert) 把 FFN 的三个矩阵 gate/up/down 拼成一个连续 buffer
#   3. 写入 STORE/L{L}_E{e}.bin；记录 layout.json
#   4. 自检：所有 routed 文件等大（±量化元数据）；shared 文件大小 ≈ n_shared × routed
#      —— 这个大小比正是第5步推断 "shared 个数" 的依据


def main():
    STORE.mkdir(exist_ok=True)
    layout = []  # TODO 填充
    (STORE / "layout.json").write_text(json.dumps(layout, indent=2))
    print(f"packed {len(layout)} experts -> {STORE}")


if __name__ == "__main__":
    main()
