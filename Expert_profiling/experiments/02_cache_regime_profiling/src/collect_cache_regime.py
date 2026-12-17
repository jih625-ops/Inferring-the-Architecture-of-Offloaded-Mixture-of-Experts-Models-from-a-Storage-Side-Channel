#!/usr/bin/env python3
"""采集：缓存部署下 expert 访问的来源构成（第一步·缓存域白盒采集）。

与 exp01 的冷加载采集互补——exp01 每次 reset 强制冷读（放大信号的人为条件），本脚本不 reset、
用**真实推理**跑一组 prompt，让 DRAM 缓存在正常三级部署下自然累积，统计每次 expert 访问走哪条路：
  source=="gpu"  → GPU 常驻命中（两信道静默）
  source=="host" → host DRAM 命中（无落盘读，但仍 H2D）
  source=="nvme" → cold miss（O_DIRECT 落盘读 + H2D）

做法：同一 runtime（gpu_capacity=2 固定）在 host_capacity_per_layer ∈ {0,2,4,6} 下各跑完整组 prompt，
每个配置前 reset 一次再顺序跑（缓存跨 prompt 累积到稳态），记录逐 host_cap 的来源计数。
这份计数由 `cache_regime_profile.py` 读取、导出三路信道签名。

> 需要 GPU + Mixtral 权重/artifacts（与 exp01 采集同依赖）。当前仓库已带一份采集好的
> `data/mixtral_cache_source_counts.json`，只做分析可直接跑 `cache_regime_profile.py`，无需本脚本。

用法： .venv/bin/python experiments/02_cache_regime_profiling/src/collect_cache_regime.py
输出： data/mixtral_cache_source_counts.json, figures/cache_collect_breakdown.png
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # experiments/02_cache_regime_profiling
PROJECT = next(p for p in EXP.parents if (p / "artifacts").exists())   # 第一步项目根
(EXP / "data").mkdir(parents=True, exist_ok=True)
(EXP / "figures").mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT / "src"))
import torch  # noqa: F401
from mixtral_runtime import MixtralOffloadRuntime

import sys as _sys, pathlib as _pl  # PROMPTS 来自基准混合数据集
for _p in _pl.Path(__file__).resolve().parents:
    for _c in (_p / "Expert_profiling" / "src", _p / "src"):
        if (_c / "prompt_dataset.py").exists():
            _sys.path.insert(0, str(_c)); break
    else:
        continue
    break
from prompt_dataset import PROMPTS  # MMLU + HumanEval + GSM8K + Alpaca(对话)
HOST_CAPS = [0, 2, 4, 6]       # 0 = 无 DRAM 层（两级）；越大 DRAM 缓存越多
GPU_CAP = 2                    # 固定（主实验配置）
OUTPUT_TOKENS = 12


def run_config(rt, host_cap):
    rt.host_capacity_per_layer = host_cap
    rt.reset(gpu=True, host=True)                  # 配置切换前清空，重新预热
    agg = {"gpu": 0, "host": 0, "nvme": 0, "nvme_bytes": 0, "accesses": 0}
    perlayer_nvme = np.zeros(32, int)
    for pr in PROMPTS:
        ids = rt.tokenizer(pr, return_tensors="pt").input_ids
        out = rt.run_ids(ids, output_tokens=OUTPUT_TOKENS, record_oracle=True)
        for e in out["events"]:
            agg["accesses"] += 1
            agg[e["source"]] += 1
            if e["source"] == "nvme":
                agg["nvme_bytes"] += e["nvme_bytes"]
                perlayer_nvme[e["layer"]] += 1
    agg["perlayer_nvme"] = perlayer_nvme.tolist()
    return agg


def main():
    print("building runtime (gpu_capacity=2) ...", flush=True)
    rt = MixtralOffloadRuntime(PROJECT, gpu_capacity_per_layer=GPU_CAP)

    results = {}
    for hc in HOST_CAPS:
        r = run_config(rt, hc)
        results[hc] = r
        print(f"  host_cap={hc}:  nvme(cold miss)={r['nvme']:4d}  host hits={r['host']:4d}  "
              f"gpu hits={r['gpu']:4d}  / {r['accesses']} accesses  "
              f"({r['nvme_bytes']/1e6:.0f} MB read)", flush=True)

    base = results[0]["nvme"]                       # host_cap=0 的 SSD 读次数 = 基线
    for hc in HOST_CAPS:
        results[hc]["ssd_signal_vs_base_pct"] = 100.0 * results[hc]["nvme"] / base if base else None
        results[hc]["signal_reduction_pct"] = 100.0 * (base - results[hc]["nvme"]) / base if base else None

    (EXP / "data" / "mixtral_cache_source_counts.json").write_text(
        json.dumps({"gpu_cap": GPU_CAP, "output_tokens": OUTPUT_TOKENS,
                    "n_prompts": len(PROMPTS), "by_host_cap": results}, indent=2))

    # ---- 图（采集速览：来源构成）----
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    hcs = [str(h) for h in HOST_CAPS]
    nvme = [results[h]["nvme"] for h in HOST_CAPS]
    host = [results[h]["host"] for h in HOST_CAPS]
    gpu = [results[h]["gpu"] for h in HOST_CAPS]
    ax.bar(hcs, gpu, label="GPU-resident", color="#2471a3")
    ax.bar(hcs, host, bottom=gpu, label="host DRAM hit", color="#27ae60")
    ax.bar(hcs, nvme, bottom=np.array(gpu) + np.array(host), label="cold miss (NVMe)", color="#c0392b")
    ax.set_xlabel("host DRAM cache capacity per layer"); ax.set_ylabel("expert accesses")
    ax.set_title("Access-source breakdown (Mixtral, gpu_cap=2)"); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(EXP / "figures" / "cache_collect_breakdown.png", dpi=140)
    plt.close(fig)

    print(f"\nSaved -> {EXP/'data'/'mixtral_cache_source_counts.json'}")
    print("  (next: cache_regime_profile.py → 三路信道签名)")


if __name__ == "__main__":
    main()
