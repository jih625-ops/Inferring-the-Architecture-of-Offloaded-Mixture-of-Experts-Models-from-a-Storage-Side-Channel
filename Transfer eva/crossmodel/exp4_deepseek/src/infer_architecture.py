#!/usr/bin/env python3
"""exp4 架构推断：用【同一份】common/arch_rules 盲恢复 DeepSeek-V2-Lite 架构。
DeepSeek 有 2 个 shared expert(合为一个 2× 模块 → 大小双峰) + dense 第 0 层(无 expert 加载)。
设备带宽沿用同一 NVMe 常数，盲测。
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
BANDWIDTH = 91521024 / 13.6


def main():
    runs = json.load(open(EXP / "results" / "inference_trace.json"))
    pr = [AR.infer(r["events"], r["prefill_end_ns"], BANDWIDTH, r["step_end_ns"]) for r in runs]
    agg = {
        "topology": pr[0]["topology"],
        "moe_layers": int(np.median([p["n_layers"] for p in pr])),      # 信标数到的是 MoE 层
        "experts_per_layer": max(p["experts_per_layer"] for p in pr),
        "topk": Counter(p["topk"] for p in pr).most_common(1)[0][0],
        "routed_expert_bytes": float(np.median([p["routed_expert_bytes"] for p in pr])),
        "shared_expert_bytes": float(np.median([p["shared_expert_bytes"] for p in pr if p["shared_expert_bytes"]])),
        "has_shared_expert": any(p["has_shared_expert"] for p in pr),
    }
    # 侧信道盲推断只给出 MoE 层数（信标数到的）。dense 第 0 层无 expert 加载，侧信道看不到。
    # 这里的"总层数"= 盲推 MoE 层 + 已知/假定的 dense 层数（取自 config），非纯侧信道结果。
    # （dense 层在原理上可由"开头一段无加载"检测，但本脚本未实现该检测，故标为配置补偿。）
    dense = CONFIG.get("first_k_dense_replace", 0)
    agg["total_layers_with_known_dense"] = agg["moe_layers"] + dense
    agg["dense_layers_from_config"] = dense
    nshared = CONFIG["n_shared_experts"]
    gt = {"total_layers": CONFIG["num_hidden_layers"], "moe_layers": CONFIG["num_hidden_layers"] - dense,
          "experts_per_layer": CONFIG["n_routed_experts"], "topk": CONFIG["num_experts_per_tok"],
          "routed_bytes": 3*CONFIG["moe_intermediate_size"]*CONFIG["hidden_size"]*2,
          "shared_bytes": 3*CONFIG["moe_intermediate_size"]*nshared*CONFIG["hidden_size"]*2,
          "hidden": CONFIG["hidden_size"], "moe_ffn": CONFIG["moe_intermediate_size"],
          "n_shared": nshared, "shared": True}
    moe_dims = AR.derive_ffn(agg["routed_expert_bytes"], bit_width=16)
    # shared 推断的 FFN / routed FFN = n_shared（侧信道可据此估 shared expert 个数）
    n_shared_est = round(agg["shared_expert_bytes"] / agg["routed_expert_bytes"])

    result = {"model": "DeepSeek-V2-Lite (bf16)", "inferred": agg, "ground_truth": gt,
              "n_shared_experts_est": n_shared_est, "derived_moe_ffn_given_hidden": moe_dims, "per_run": pr}
    (EXP / "results" / "arch_inference.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print("="*64)
    print("DeepSeek-V2-Lite — BLIND recovery (final shared rules; 2 shared experts + dense L0)")
    print(f"{'parameter':34s}{'inferred':>12s}{'truth':>10s}  ok")
    print("-"*64)
    rows = [("MoE layers (beacon, blind)", agg["moe_layers"], gt["moe_layers"]),
            ("total layers (MoE+known dense)", agg["total_layers_with_known_dense"], gt["total_layers"]),
            ("# experts/layer", agg["experts_per_layer"], gt["experts_per_layer"]),
            ("top-k (routed)", agg["topk"], gt["topk"]),
            ("routed expert MB", round(agg["routed_expert_bytes"]/1e6,1), round(gt["routed_bytes"]/1e6,1)),
            ("shared present", agg["has_shared_expert"], gt["shared"]),
            ("shared expert MB", round(agg["shared_expert_bytes"]/1e6,1), round(gt["shared_bytes"]/1e6,1)),
            ("# shared experts", n_shared_est, gt["n_shared"])]
    for name, est, truth in rows:
        ok = "OK" if (est==truth or (isinstance(est,(int,float)) and not isinstance(est,bool) and abs(est-truth)<=0.12*max(1,truth))) else "~"
        print(f"{name:34s}{str(est):>12s}{str(truth):>10s}  {ok}")
    print(f"{"topology":34s}{agg['topology']:>22s}")
    print(f"\nderived MoE-FFN given hidden: {moe_dims}  (truth hidden={gt['hidden']}, moe_ffn={gt['moe_ffn']})")

    # 图
    r = runs[0]; ev = sorted(r["events"], key=AR._t); pe = r["prefill_end_ns"]
    nvr = np.array([AR.nvme_ms(e) for e in ev])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    _, sm, lg, thr = AR.classify_sizes(ev)
    axes[0].hist(nvr, bins=60, color="#16a085")
    axes[0].axvline(thr, color="red", ls="--", label=f"size split {thr:.1f}ms")
    axes[0].set_xlabel("NVMe-read duration (ms)")
    axes[0].set_title(f"bimodal: routed {sm:.1f}ms vs shared {lg:.1f}ms (~{n_shared_est}x)\n= shared expert(s) detected")
    axes[0].legend(fontsize=8)
    pref = [e for e in ev if AR._t(e) < pe]
    per_layer, cur = [], 0
    for e in pref:
        if AR.nvme_ms(e) <= thr: cur += 1
        else: per_layer.append(cur); cur = 0
    axes[1].plot(per_layer, "-o", ms=3, color="#2471a3")
    axes[1].axhline(agg["experts_per_layer"], color="gray", ls=":", label=f"pool={agg['experts_per_layer']}")
    axes[1].set_xlabel("MoE layer (shared beacon, #=%d; +1 dense L0)" % len(per_layer))
    axes[1].set_ylabel("routed loads / layer")
    axes[1].set_title("layers & experts via shared beacon\n(dense layer 0 invisible)")
    axes[1].legend(fontsize=8)
    fig.suptitle("exp4: blind recovery of DeepSeek-V2-Lite (shared experts + dense layer)")
    fig.tight_layout(rect=[0,0,1,0.93])
    (EXP/"figures").mkdir(exist_ok=True)
    fig.savefig(EXP / "figures" / "deepseek_inference.png", dpi=140)
    print(f"\nSaved -> {EXP}")


if __name__ == "__main__":
    main()
