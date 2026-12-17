#!/usr/bin/env python3
"""模板·第4步：在目标模型上跑真实推理，记录加载事件时序（侧信道可观测量）。

可观测量 = 每次 expert 加载的 (NVMe 读窗口, H2D 窗口, ready)。标签 (layer,expert) 只存作验证
ground truth —— 架构推断（第5步）**不得使用**。
用法： .venv/bin/python expN_yourmodel/src/collect_inference_trace.py
输出： results/inference_trace.json
"""
from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TE = EXP.parent
sys.path.insert(0, str(HERE))
from your_runtime import YourOffloadRuntime            # TODO 改成你的 runtime

PROJECT = (TE / "common" / "expert_profiling").resolve()   # artifacts 根（软链复用）

PROMPTS = [   # TODO 几个不同领域、够长的 prompt，拉长 decode 让更多 expert 被观测到
    "The theory of general relativity describes gravity as the curvature of spacetime.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr",
    "To solve the integral, we first apply integration by parts and then substitute u equals",
]


def main():
    rt = YourOffloadRuntime(PROJECT, gpu_capacity_per_layer=1)   # 容量=1 放大未命中
    runs = []
    for prompt in PROMPTS:
        ids = rt.tokenizer(prompt, return_tensors="pt").input_ids
        out = rt.run_ids(ids, output_tokens=6, record_oracle=True)
        events = [{
            "order": i,
            "nvme_read_start_ns": e.get("nvme_read_start_ns"),
            "nvme_read_end_ns": e.get("nvme_read_end_ns"),
            "h2d_start_ns": e.get("h2d_start_ns"),
            "h2d_end_ns": e.get("h2d_end_ns"),
            "ready_ns": e.get("ready_ns"),
            "phase": e.get("phase"),
            # ---- 以下仅验证用，推断不读 ----
            "_gt_layer": e["layer"], "_gt_expert": e["expert_id"],
        } for i, e in enumerate(out["events"]) if e.get("source") == "nvme"]
        runs.append({"events": events,
                     "prefill_end_ns": out["prefill_end_ns"],
                     "step_end_ns": out["step_end_ns"]})

    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "inference_trace.json").write_text(json.dumps(runs, indent=2))
    print(f"wrote results/inference_trace.json  ({len(runs)} runs)")


if __name__ == "__main__":
    main()
