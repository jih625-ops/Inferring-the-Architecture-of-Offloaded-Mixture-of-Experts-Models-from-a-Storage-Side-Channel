#!/usr/bin/env python3
"""Phase A 采集：在 Mixtral 上跑真实推理，记录加载事件时序作为侧信道可观测量。

可观测量 = 每次 expert 加载的 (起始时刻, 时长, NVMe 读窗口, H2D 窗口)。在 expert_profiling 中
已证明 NVMe/load 探针能可靠检测每次加载及其时长，故此处用 run_ids 的事件时间线作为"攻击者
重建出的加载流"。标签 (layer, expert_id) 仅留作验证 ground truth，架构推断不得使用。

用法： .venv/bin/python crossmodel/exp1_mixtral/src/collect_inference_trace.py
输出： results/inference_trace.json
"""
from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TE = EXP.parent
MIX = TE / "common" / "mixtral_infra"
sys.path.insert(0, str(MIX))
import torch  # noqa
from mixtral_runtime import MixtralOffloadRuntime  # noqa

PROJECT = (TE / "common" / "expert_profiling").resolve()   # artifacts 根

import sys as _sys, pathlib as _pl  # PROMPTS 来自基准混合数据集
for _p in _pl.Path(__file__).resolve().parents:
    for _c in (_p / "Expert_profiling" / "src", _p / "src"):
        if (_c / "prompt_dataset.py").exists():
            _sys.path.insert(0, str(_c)); break
    else:
        continue
    break
from prompt_dataset import PROMPTS  # MMLU + HumanEval + GSM8K + Alpaca(对话)


def main():
    # gpu_capacity=1 让更多路由 expert 变成未命中，从而被观测到（放大可观测加载数）
    rt = MixtralOffloadRuntime(PROJECT, gpu_capacity_per_layer=1)
    runs = []
    for pi, prompt in enumerate(PROMPTS):
        ids = rt.tokenizer(prompt, return_tensors="pt").input_ids
        out = rt.run_ids(ids, output_tokens=6, record_oracle=True)
        # 只保留与"可观测时序 + 验证标签"相关的字段
        events = [{
            "order": i,
            "load_start_ns": e["h2d_start_ns"] if e["h2d_start_ns"] else e.get("nvme_read_start_ns"),
            "nvme_read_start_ns": e.get("nvme_read_start_ns"),
            "nvme_read_end_ns": e.get("nvme_read_end_ns"),
            "h2d_start_ns": e.get("h2d_start_ns"),
            "h2d_end_ns": e.get("h2d_end_ns"),
            "ready_ns": e.get("ready_ns"),
            "source": e.get("source"),
            "phase": e.get("phase"),
            # ---- 以下为 ground-truth 标签，仅验证用 ----
            "_gt_layer": e["layer"],
            "_gt_expert": e["expert_id"],
        } for i, e in enumerate(out["events"]) if e.get("source") == "nvme"]
        runs.append({
            "prompt_idx": pi,
            "n_input_tokens": int(ids.shape[1]),
            "output_tokens": 6,
            "start_ns": out["start_ns"],
            "prefill_end_ns": out["prefill_end_ns"],
            "step_end_ns": out["step_end_ns"],
            "end_ns": out["end_ns"],
            "gpu_hits": out["gpu_hits"], "gpu_misses": out["gpu_misses"],
            "n_events": len(events),
            "events": events,
        })
        print(f"prompt {pi}: {ids.shape[1]} tok, misses={out['gpu_misses']}, "
              f"nvme_load_events={len(events)}", flush=True)

    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "inference_trace.json").write_text(json.dumps(runs, indent=1))
    print("saved results/inference_trace.json")


if __name__ == "__main__":
    main()
