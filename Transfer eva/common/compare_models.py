#!/usr/bin/env python3
"""三模型对比图：同一份 arch_rules 盲推断 Mixtral / Qwen / OLMoE 的架构 vs ground truth。"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TE = Path(__file__).resolve().parent.parent / "crossmodel"
RES = {
    "Mixtral-8x7B": TE / "exp1_mixtral/results/arch_inference.json",
    "Qwen1.5-MoE": TE / "exp2_qwen/results/arch_inference.json",
    "OLMoE-1B-7B": TE / "exp3_olmoe/results/arch_inference.json",
    "DeepSeek-V2-Lite": TE / "exp4_deepseek/results/arch_inference.json",
}
data = {k: json.load(open(v)) for k, v in RES.items()}


def getf(d, keys):
    for k in keys:
        if k in d:
            return d[k]
    return None

# 盲推值：其余用 n_layers；DeepSeek 用 moe_layers(信标数到的, dense 层侧信道看不到)。
# 真值用总层数，故 DeepSeek 显示 26/27（差 1 = 不可见的 dense 层），不做 config 补偿。
for m in data:
    i, g = data[m]["inferred"], data[m]["ground_truth"]
    i["_layers"] = getf(i, ["n_layers", "moe_layers"])
    g["_layers"] = getf(g, ["n_layers", "total_layers"])

params = ["_layers", "experts_per_layer", "topk"]
plabel = {"_layers": "# layers", "experts_per_layer": "# experts/layer", "topk": "top-k"}

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
models = list(data)
colors = {"Mixtral-8x7B": "#2471a3", "Qwen1.5-MoE": "#8e44ad", "OLMoE-1B-7B": "#27ae60",
          "DeepSeek-V2-Lite": "#16a085"}
for ax, p in zip(axes, params):
    x = np.arange(len(models))
    inf = [data[m]["inferred"][p] for m in models]
    tru = [data[m]["ground_truth"][p] for m in models]
    ax.bar(x - 0.2, tru, 0.4, label="ground truth", color="#bbbbbb")
    ax.bar(x + 0.2, inf, 0.4, label="inferred (blind)", color=[colors[m] for m in models])
    for i, (a, b) in enumerate(zip(tru, inf)):
        ax.text(i - 0.2, a, str(a), ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.2, b, str(b), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([m.replace("-V2-Lite","").replace("1.5-MoE","1.5").replace("-1B-7B","").replace("-8x7B","") for m in models], fontsize=9)
    ax.set_title(plabel[p]); ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=8)
fig.suptitle("Same side-channel rules recover 4 very different MoE architectures (blind)", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(TE / "comparison_4models.png", dpi=140)
print("saved comparison_4models.png")

# 打印总表
print()
print(f"{'model':16s}{'layers':>12s}{'experts':>12s}{'top-k':>10s}{'routedMB':>14s}{'shared':>12s}")
print(f"{'(inferred/truth)':16s}")
for m in models:
    i, g = data[m]["inferred"], data[m]["ground_truth"]
    rb = i["routed_expert_bytes"] / 1e6
    gb = g.get("routed_bytes", g.get("expert_bytes")) / 1e6
    lay = f"{i['_layers']}/{g['_layers']}"
    exp = f"{i['experts_per_layer']}/{g['experts_per_layer']}"
    tk = f"{i['topk']}/{g['topk']}"
    sz = f"{rb:.1f}/{gb:.1f}"
    sh = f"{i['has_shared_expert']}/{g['shared']}"
    print(f"{m:16s}{lay:>12s}{exp:>12s}{tk:>10s}{sz:>14s}{sh:>12s}")
