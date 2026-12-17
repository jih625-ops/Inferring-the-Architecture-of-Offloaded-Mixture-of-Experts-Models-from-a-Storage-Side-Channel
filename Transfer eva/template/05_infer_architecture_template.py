#!/usr/bin/env python3
"""模板·第5步：用 common/arch_rules 的统一规律，只凭加载时序盲恢复架构，再与 config 核对。

arch_rules.py 是四模型**冻结共用**的 —— 加新模型不要为它单独改参数；真要改，四个实验都得重跑。
用法： .venv/bin/python expN_yourmodel/src/infer_architecture.py
输出： results/arch_inference.json
"""
from __future__ import annotations
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TE = EXP.parent
sys.path.insert(0, str(TE / "common"))
import arch_rules as AR   # infer(events, prefill_end_ns, bandwidth_bytes_per_ms, step_end_ns)

# 设备带宽：目标 NVMe 的物理属性，须隔离单文件读独立标定（四实验共用同一常数）。
BANDWIDTH = 91521024 / 13.6     # bytes/ms   TODO 用你标定的值
BIT_WIDTH = 16                  # TODO bf16=16 / AWQ4=4
META_OVERHEAD = 0.0             # TODO 量化元数据开销（AWQ4 ~0.035，bf16 0）


def main():
    runs = json.load(open(EXP / "results" / "inference_trace.json"))
    pr = [AR.infer(r["events"], r["prefill_end_ns"], BANDWIDTH, r["step_end_ns"]) for r in runs]

    has_shared = any(p["has_shared_expert"] for p in pr)
    agg = {
        "topology": pr[0]["topology"],
        "n_layers": int(np.median([p["n_layers"] for p in pr])),
        "experts_per_layer": max(p["experts_per_layer"] for p in pr),   # 跨 prompt 取最大（池饱和）
        "topk": Counter(p["topk"] for p in pr).most_common(1)[0][0],
        "routed_expert_bytes": float(np.median([p["routed_expert_bytes"] for p in pr])),
        "has_shared_expert": has_shared,
        "shared_expert_bytes": (float(np.median([p["shared_expert_bytes"] for p in pr
                                                 if p["shared_expert_bytes"]])) if has_shared else None),
    }
    # shared 个数 = shared / routed 大小比（真·侧信道推断）
    agg["n_shared_experts"] = (round(agg["shared_expert_bytes"] / agg["routed_expert_bytes"])
                               if has_shared else 0)
    # 给定 hidden 反解 FFN 维度
    agg["ffn_given_hidden"] = AR.derive_ffn(agg["routed_expert_bytes"],
                                            bit_width=BIT_WIDTH, meta_overhead=META_OVERHEAD)

    cfg = json.load(open(EXP / "model_src" / "config.json"))   # 仅核对真值，推断不碰
    result = {"model": EXP.name, "inferred": agg, "config_for_check": cfg, "per_run": pr}
    (EXP / "results" / "arch_inference.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=float))
    print(json.dumps(agg, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
