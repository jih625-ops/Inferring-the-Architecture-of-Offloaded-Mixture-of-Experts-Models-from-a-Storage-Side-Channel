#!/usr/bin/env python3
"""⑤ exp5 盲测：用【冻结的】common/arch_rules 盲恢复 Granite-3.0-MoE 架构。
Granite 无 shared expert、全部层均为 MoE → 走 arch_rules 的「无 shared / decode 步分层」路径。
设备带宽沿用 exp1-4 同一个 NVMe 物理常数（模型无关、独立基准可测），盲测。

纪律：先只用时序跑出推断并落盘/打印；之后才读 config.json 做核对打分。arch_rules 一字未改。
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

BANDWIDTH = 91521024 / 13.6   # 与 exp1-4 相同的 NVMe 带宽常数（bytes/ms），不随模型改


def main():
    runs = json.load(open(EXP / "results" / "inference_trace.json"))

    # ---------- 第一步：只用时序盲推（此处不碰 config） ----------
    pr = [AR.infer(r["events"], r["prefill_end_ns"], BANDWIDTH, r["step_end_ns"]) for r in runs]
    agg = {
        "topology": pr[0]["topology"],
        "n_layers": int(np.median([p["n_layers"] for p in pr])),
        "experts_per_layer": max(p["experts_per_layer"] for p in pr),
        "topk": Counter(p["topk"] for p in pr).most_common(1)[0][0],
        "routed_expert_bytes": float(np.median([p["routed_expert_bytes"] for p in pr])),
        "has_shared_expert": any(p["has_shared_expert"] for p in pr),
        "two_expert_sizes": any(p["two_expert_sizes"] for p in pr),
    }
    moe_dims = AR.derive_ffn(agg["routed_expert_bytes"], bit_width=16)
    print("="*66)
    print("Granite-3.0-3b-a800m — BLIND inference (timing only; arch_rules frozen)")
    print("="*66)
    print(json.dumps({**agg, "derived_moe_ffn_given_hidden": moe_dims}, indent=1))
    print("per-run n_layers:", [p["n_layers"] for p in pr],
          "| experts/layer:", [p["experts_per_layer"] for p in pr],
          "| topk:", [p["topk"] for p in pr])

    # ---------- 第二步：现在才读 config 做核对 ----------
    CONFIG = json.load(open(EXP / "model_src" / "config.json"))
    hidden = CONFIG["hidden_size"]; inter = CONFIG["intermediate_size"]
    gt = {"n_layers": CONFIG["num_hidden_layers"],
          "experts_per_layer": CONFIG["num_local_experts"],
          "topk": CONFIG["num_experts_per_tok"],
          "routed_bytes": 3 * inter * hidden * 2,
          "hidden": hidden, "moe_ffn": inter, "shared": False}

    result = {"model": "granite-3.0-3b-a800m-base (bf16)", "inferred": agg,
              "derived_moe_ffn_given_hidden": moe_dims, "ground_truth": gt, "per_run": pr}
    (EXP / "results" / "arch_inference.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print("\n" + "="*66)
    print(f"{'parameter':30s}{'inferred':>12s}{'truth':>10s}  ok")
    print("-"*66)
    rows = [("MoE layers (decode-seg, blind)", agg["n_layers"], gt["n_layers"]),
            ("# experts/layer (lower bound)", agg["experts_per_layer"], gt["experts_per_layer"]),
            ("top-k (routed)", agg["topk"], gt["topk"]),
            ("routed expert MB", round(agg["routed_expert_bytes"]/1e6, 2), round(gt["routed_bytes"]/1e6, 2)),
            ("has shared expert", agg["has_shared_expert"], gt["shared"])]
    for name, est, truth in rows:
        if isinstance(est, bool) or isinstance(truth, bool):
            ok = "OK" if est == truth else "X"
        else:
            ok = "OK" if (est == truth or abs(est - truth) <= 0.12 * max(1, truth)) else "~"
        print(f"{name:30s}{str(est):>12s}{str(truth):>10s}  {ok}")
    print(f"{'topology':30s}{agg['topology']:>22s}")
    print(f"\nderived MoE-FFN given hidden: {moe_dims}  (truth hidden={hidden}, moe_ffn={inter})")

    # ---------- 图 ----------
    r = runs[int(np.argmax([len(x['events']) for x in runs]))]
    ev = sorted(r["events"], key=AR._t); pe = r["prefill_end_ns"]
    dec = [e for e in ev if AR._t(e) >= pe]
    nvr = np.array([AR.nvme_ms(e) for e in ev])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].hist(nvr, bins=60, color="#8e44ad")
    axes[0].set_xlabel("NVMe-read duration (ms)")
    axes[0].set_title(f"single size mode (no shared expert)\nrouted ~{np.median(nvr):.2f}ms")
    # decode 第一步按 seg_layers 分块，画每块大小（应≈top-k）
    if len(r["step_end_ns"]) >= 2:
        seg = [e for e in dec if r["step_end_ns"][0] <= AR._t(e) < r["step_end_ns"][1]]
        blocks, _ = AR.seg_layers(seg)
        sizes = [len(b) for b in blocks]
        axes[1].plot(sizes, "-o", ms=3, color="#2471a3")
        axes[1].axhline(agg["topk"], color="red", ls=":", label=f"top-k={agg['topk']}")
        axes[1].set_xlabel(f"MoE layer within 1 decode step (#blocks={len(sizes)})")
        axes[1].set_ylabel("routed loads / layer")
        axes[1].set_title(f"decode-step layer segmentation\n→ {agg['n_layers']} layers, top-k {agg['topk']}")
        axes[1].legend(fontsize=8)
    fig.suptitle("exp5: blind recovery of Granite-3.0-MoE (no shared, all-MoE layers)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    (EXP / "figures").mkdir(exist_ok=True)
    fig.savefig(EXP / "figures" / "granite_inference.png", dpi=140)
    print(f"\nSaved -> {EXP}")


if __name__ == "__main__":
    main()
