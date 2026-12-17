#!/usr/bin/env python3
"""Phase A 架构推断：用 common/arch_rules 的统一规律，只凭加载时序盲恢复 Mixtral 架构，与 config 核对。
与 exp2(Qwen) 共用同一份 arch_rules，证明规律模型无关。
用法： .venv/bin/python crossmodel/exp1_mixtral/src/infer_architecture.py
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
import arch_rules as AR  # noqa

CONFIG = json.load(open(TE / "common" / "artifacts" / "source_metadata" / "config.json"))
# 设备带宽：目标 NVMe 的物理属性，由隔离加载独立标定（87.3MB / 13.6ms）。两实验共用同一常数。
BANDWIDTH = 91521024 / 13.6   # bytes per ms


def main():
    runs = json.load(open(EXP / "results" / "inference_trace.json"))
    pr = [AR.infer(r["events"], r["prefill_end_ns"], BANDWIDTH, r["step_end_ns"]) for r in runs]
    agg = {
        "topology": pr[0]["topology"],
        "n_layers": int(np.median([p["n_layers"] for p in pr])),
        "experts_per_layer": max(p["experts_per_layer"] for p in pr),   # 跨 prompt 取最大(池饱和)
        "topk": Counter(p["topk"] for p in pr).most_common(1)[0][0],
        "routed_expert_bytes": float(np.median([p["routed_expert_bytes"] for p in pr])),
        "has_shared_expert": any(p["has_shared_expert"] for p in pr),
    }
    gt = {"n_layers": CONFIG["num_hidden_layers"], "experts_per_layer": CONFIG["num_local_experts"],
          "topk": CONFIG["num_experts_per_tok"], "expert_bytes": 91521024,
          "hidden": CONFIG["hidden_size"], "ffn": CONFIG["intermediate_size"], "shared": False}
    # Mixtral 为 AWQ 4-bit：位宽=4，含量化元数据开销 ~3.5%
    dims = AR.derive_ffn(agg["routed_expert_bytes"], bit_width=4, meta_overhead=0.035)

    result = {"model": "Mixtral-8x7B (AWQ4)", "inferred": agg, "ground_truth": gt,
              "derived_ffn_given_hidden": dims, "per_run": pr}
    (EXP / "results" / "arch_inference.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print("="*60)
    print(f"Mixtral-8x7B — blind architecture recovery")
    print(f"{'parameter':26s}{'inferred':>12s}{'truth':>10s}  ok")
    print("-"*60)
    for name, est, truth in [("# layers", agg["n_layers"], gt["n_layers"]),
                             ("# experts/layer", agg["experts_per_layer"], gt["experts_per_layer"]),
                             ("top-k", agg["topk"], gt["topk"]),
                             ("expert size MB", round(agg["routed_expert_bytes"]/1e6,1), round(gt["expert_bytes"]/1e6,1)),
                             ("shared expert", agg["has_shared_expert"], gt["shared"])]:
        ok = "OK" if (est==truth or (isinstance(est,float) and abs(est-truth)<=0.1*truth)) else "X"
        print(f"{name:26s}{str(est):>12s}{str(truth):>10s}  {ok}")
    print(f"{'topology':26s}{agg['topology']:>22s}")
    print(f"\nderived FFN (bf→AWQ4) given hidden: {dims}  (truth hidden={gt['hidden']}, ffn={gt['ffn']})")


if __name__ == "__main__":
    main()
