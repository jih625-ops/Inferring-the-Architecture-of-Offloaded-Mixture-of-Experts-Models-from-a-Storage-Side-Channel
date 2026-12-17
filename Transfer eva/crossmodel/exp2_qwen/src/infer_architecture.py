#!/usr/bin/env python3
"""Phase B 架构推断：用 common/arch_rules 的【同一份】规律，盲恢复 Qwen1.5-MoE-A2.7B 架构，与 config 核对。
设备带宽沿用 exp1 在同一 NVMe 上标定的常数（不看 Qwen 数据，保证盲测）。
用法： .venv/bin/python crossmodel/exp2_qwen/src/infer_architecture.py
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
# 设备带宽：与 exp1 完全相同的常数（同一块 NVMe 上标定），不使用任何 Qwen 数据 → 真正盲测。
BANDWIDTH = 91521024 / 13.6   # bytes per ms


def main():
    runs = json.load(open(EXP / "results" / "inference_trace.json"))
    pr = [AR.infer(r["events"], r["prefill_end_ns"], BANDWIDTH, r["step_end_ns"]) for r in runs]
    agg = {
        "topology": pr[0]["topology"],
        "n_layers": int(np.median([p["n_layers"] for p in pr])),
        "experts_per_layer": max(p["experts_per_layer"] for p in pr),   # 跨 prompt 取最大(池饱和到 60)
        "topk": Counter(p["topk"] for p in pr).most_common(1)[0][0],
        "routed_expert_bytes": float(np.median([p["routed_expert_bytes"] for p in pr])),
        "shared_expert_bytes": float(np.median([p["shared_expert_bytes"] for p in pr if p["shared_expert_bytes"]])),
        "has_shared_expert": any(p["has_shared_expert"] for p in pr),
        "two_expert_sizes": any(p["two_expert_sizes"] for p in pr),
    }
    gt = {"n_layers": CONFIG["num_hidden_layers"], "experts_per_layer": CONFIG["num_experts"],
          "topk": CONFIG["num_experts_per_tok"],
          "routed_bytes": 3*CONFIG["moe_intermediate_size"]*CONFIG["hidden_size"]*2,
          "shared_bytes": 3*CONFIG["shared_expert_intermediate_size"]*CONFIG["hidden_size"]*2,
          "hidden": CONFIG["hidden_size"], "moe_ffn": CONFIG["moe_intermediate_size"],
          "shared_ffn": CONFIG["shared_expert_intermediate_size"], "shared": True}
    # Qwen 为 bf16(16-bit)：反解 routed/shared FFN
    moe_dims = AR.derive_ffn(agg["routed_expert_bytes"], bit_width=16)
    shared_dims = AR.derive_ffn(agg["shared_expert_bytes"], bit_width=16)

    result = {"model": "Qwen1.5-MoE-A2.7B (bf16)", "inferred": agg, "ground_truth": gt,
              "derived_moe_ffn_given_hidden": moe_dims, "derived_shared_ffn_given_hidden": shared_dims,
              "per_run": pr}
    (EXP / "results" / "arch_inference.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print("="*62)
    print("Qwen1.5-MoE-A2.7B — BLIND architecture recovery (same rules as Mixtral)")
    print(f"{'parameter':28s}{'inferred':>12s}{'truth':>10s}  ok")
    print("-"*62)
    rows = [("# layers", agg["n_layers"], gt["n_layers"]),
            ("# experts/layer", agg["experts_per_layer"], gt["experts_per_layer"]),
            ("top-k", agg["topk"], gt["topk"]),
            ("routed expert MB", round(agg["routed_expert_bytes"]/1e6,1), round(gt["routed_bytes"]/1e6,1)),
            ("shared expert present", agg["has_shared_expert"], gt["shared"]),
            ("shared expert MB", round(agg["shared_expert_bytes"]/1e6,1), round(gt["shared_bytes"]/1e6,1))]
    for name, est, truth in rows:
        ok = "OK" if (est==truth or (isinstance(est,(int,float)) and not isinstance(est,bool)
                      and abs(est-truth)<=0.12*truth)) else "X"
        print(f"{name:28s}{str(est):>12s}{str(truth):>10s}  {ok}")
    print(f"{'topology':28s}{agg['topology']:>22s}")
    print(f"\nderived MoE-FFN given hidden: {moe_dims}  (truth hidden={gt['hidden']}, moe_ffn={gt['moe_ffn']})")
    print(f"derived shared-FFN given hidden: {shared_dims}  (truth shared_ffn={gt['shared_ffn']})")

    # ---- 图：Qwen 特有的双峰大小 + 层分块 ----
    r = runs[0]; ev = sorted(r["events"], key=AR._t); pe = r["prefill_end_ns"]
    nvr = np.array([AR.nvme_ms(e) for e in ev])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].hist(nvr, bins=60, color="#8e44ad")
    _, sm, lg, thr = AR.classify_sizes(ev)
    axes[0].axvline(thr, color="red", ls="--", label=f"size split {thr:.1f}ms")
    axes[0].set_xlabel("NVMe-read duration (ms)")
    axes[0].set_title(f"bimodal size: routed {sm:.1f}ms vs shared {lg:.1f}ms\n= detected shared expert")
    axes[0].legend(fontsize=8)
    pref = [e for e in ev if AR._t(e) < pe]
    # 用 shared(大)加载作层定界符统计每层 routed 加载数
    per_layer, cur = [], 0
    for e in pref:
        if AR.nvme_ms(e) <= thr:
            cur += 1
        else:
            per_layer.append(cur); cur = 0
    axes[1].plot(per_layer, "-o", ms=3, color="#2471a3")
    axes[1].axhline(agg["experts_per_layer"], color="gray", ls=":", label=f"pool={agg['experts_per_layer']}")
    axes[1].set_xlabel("layer (delimited by shared-expert beacon, #=%d)" % len(per_layer))
    axes[1].set_ylabel("routed loads / layer")
    axes[1].set_title("layers & experts/layer via shared-expert beacon")
    axes[1].legend(fontsize=8)
    fig.suptitle("Phase B: blind recovery of Qwen architecture (shared-expert signature)")
    fig.tight_layout(rect=[0,0,1,0.94])
    (EXP/"figures").mkdir(exist_ok=True)
    fig.savefig(EXP / "figures" / "phaseB_inference.png", dpi=140)
    print(f"\nSaved -> {EXP}")


if __name__ == "__main__":
    main()
