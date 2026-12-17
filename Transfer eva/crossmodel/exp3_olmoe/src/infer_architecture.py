#!/usr/bin/env python3
"""exp3 架构推断：用【同一份】common/arch_rules 盲恢复 OLMoE-1B-7B 架构。
OLMoE 无 shared expert（走 gap 分块分支）、top-8、64 expert、16 层 —— 压力测试无信标层计数。
设备带宽沿用同一 NVMe 标定常数（盲测）。
"""
from __future__ import annotations
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TE = EXP.parent
sys.path.insert(0, str(TE / "common"))
import arch_rules as AR  # noqa

CONFIG = json.load(open(EXP / "model_src" / "config.json"))
BANDWIDTH = 91521024 / 13.6   # 同一 NVMe 标定常数


def main():
    runs = json.load(open(EXP / "results" / "inference_trace.json"))
    pr = [AR.infer(r["events"], r["prefill_end_ns"], BANDWIDTH, r["step_end_ns"]) for r in runs]
    n_layers = int(np.median([p["n_layers"] for p in pr]))
    # 无 shared 且大池+路由不均衡：experts/层由 prefill 加载数/层数估计，取跨 prompt 最大。
    # 这是【下界】（只见被激活的 expert，罕用 expert 可能不出现）。
    experts_lb = max(round(p["n_prefill_loads"] / n_layers) for p in pr)
    agg = {
        "topology": pr[0]["topology"],
        "n_layers": n_layers,
        "experts_per_layer": experts_lb,
        "experts_per_layer_is_lower_bound": True,
        "topk": Counter(p["topk"] for p in pr).most_common(1)[0][0],
        "routed_expert_bytes": float(np.median([p["routed_expert_bytes"] for p in pr])),
        "has_shared_expert": any(p["has_shared_expert"] for p in pr),
    }
    gt = {"n_layers": CONFIG["num_hidden_layers"], "experts_per_layer": CONFIG["num_experts"],
          "topk": CONFIG["num_experts_per_tok"],
          "routed_bytes": 3*CONFIG["intermediate_size"]*CONFIG["hidden_size"]*2,
          "hidden": CONFIG["hidden_size"], "ffn": CONFIG["intermediate_size"], "shared": False}
    dims = AR.derive_ffn(agg["routed_expert_bytes"], bit_width=16)

    result = {"model": "OLMoE-1B-7B (bf16)", "inferred": agg, "ground_truth": gt,
              "derived_ffn_given_hidden": dims, "per_run": pr}
    (EXP / "results" / "arch_inference.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print("="*60)
    print("OLMoE-1B-7B — BLIND recovery (same rules; no shared expert)")
    print(f"{'parameter':26s}{'inferred':>12s}{'truth':>10s}  ok")
    print("-"*60)
    for name, est, truth in [("# layers", agg["n_layers"], gt["n_layers"]),
                             ("# experts/layer", agg["experts_per_layer"], gt["experts_per_layer"]),
                             ("top-k", agg["topk"], gt["topk"]),
                             ("routed expert MB", round(agg["routed_expert_bytes"]/1e6,1), round(gt["routed_bytes"]/1e6,1)),
                             ("shared expert", agg["has_shared_expert"], gt["shared"])]:
        ok = "OK" if (est==truth or (isinstance(est,(int,float)) and not isinstance(est,bool) and abs(est-truth)<=0.15*truth)) else "~"
        print(f"{name:26s}{str(est):>12s}{str(truth):>10s}  {ok}")
    print(f"{'topology':26s}{agg['topology']:>22s}")
    print(f"\nderived FFN given hidden: {dims}  (truth hidden={gt['hidden']}, ffn={gt['ffn']})")
    print(f"per-run n_layers: {[p['n_layers'] for p in pr]} (truth {gt['n_layers']})")


if __name__ == "__main__":
    main()
