#!/usr/bin/env python3
"""采集：在 DeepSeek-V2-Lite（卸载部署）上跑真实推理，记录加载事件时序。
与 exp1 同样的可观测量；标签(layer, expert_id; 60=shared)仅验证用。
用法： .venv/bin/python crossmodel/exp4_deepseek/src/collect_inference_trace.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import torch  # noqa
from deepseek_runtime import DeepseekOffloadRuntime  # noqa

# 较长 prompt：让每层尽量多的 routed expert（共 60）在 prefill 被激活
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
    rt = DeepseekOffloadRuntime(EXP / "model_src", EXP / "expert_store_deepseek", gpu_capacity_per_layer=1)
    runs = []
    for pi, prompt in enumerate(PROMPTS):
        ids = rt.tokenizer(prompt, return_tensors="pt").input_ids
        out = rt.run_ids(ids, output_tokens=6, record_oracle=True)
        ev = [{
            "nvme_read_start_ns": e["nvme_read_start_ns"], "nvme_read_end_ns": e["nvme_read_end_ns"],
            "h2d_start_ns": e["h2d_start_ns"], "h2d_end_ns": e["h2d_end_ns"],
            "load_start_ns": e["nvme_read_start_ns"], "ready_ns": e["ready_ns"],
            "source": e["source"], "phase": e["phase"],
            "_gt_layer": e["layer"], "_gt_expert": e["expert_id"],
        } for e in out["events"]]
        runs.append({
            "prompt_idx": pi, "n_input_tokens": int(ids.shape[1]), "output_tokens": 6,
            "start_ns": out["start_ns"], "prefill_end_ns": out["prefill_end_ns"],
            "step_end_ns": out["step_end_ns"], "end_ns": out["end_ns"],
            "gpu_misses": out["gpu_misses"], "n_events": len(ev), "events": ev,
        })
        print(f"prompt {pi}: {ids.shape[1]} tok, load_events={len(ev)}", flush=True)
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / "inference_trace.json").write_text(json.dumps(runs, indent=1))
    print("saved results/inference_trace.json")


if __name__ == "__main__":
    main()
