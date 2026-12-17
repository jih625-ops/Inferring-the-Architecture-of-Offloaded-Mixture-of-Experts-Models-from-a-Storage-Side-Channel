#!/usr/bin/env python3
"""白盒 per-expert profiling 分析（全 32 层）。

从已采集的 per-expert trace（L{00..31} × E0-7，各若干 repeat，4 信道）出发，配合
expert_store 的物理磁盘布局（filefrag），系统刻画每个 expert 的信道特征、可区分性，
以及信号的物理根源。自动识别当前存在的层。

输出：
  analysis/results/whitebox_summary.json
  analysis/figures/channel_<name>.png     —— 每信道一张 (layer×expert) 热图
  analysis/figures/overall_signal.png      —— 一张整体：各信道逐层信号强度
  analysis/figures/proxy_load_vs_nvme.png  —— 机制：load↔NVMe 代理（信号最强的层）
  analysis/figures/distinguishability.png  —— 可区分性（信号最强的层）

用法：  .venv/bin/python src/whitebox_profiling.py
"""
from __future__ import annotations

import json
import re
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# 本验证脚本在 experiments/NN_*/src/ 下；数据读共享根（含 artifacts/L**_E*），输出写本验证目录。
HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # experiments/01_whitebox_profiling
PROJECT = next(p for p in EXP.parents if (p / "artifacts").exists())
ROOT = PROJECT                                      # 共享数据根
DATA = PROJECT / "raw_traces"                       # 逐 expert 原始 trace 根（L**/E*/results）
ARTIFACTS = PROJECT / "artifacts"
OUT = EXP                                           # 本验证输出目录
(OUT / "results").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

EXPERTS = list(range(8))
# 展示用信道（trace 字段 -> 聚合方式）；load 单列处理
CHANNELS = {
    "nvme_p99": ("nvme_lat_us", "p99"),
    "pcie_p99": ("pcie_lat_us", "p99"),
    "ssd_p99": ("ssd_lat_us", "p99"),
    "stg_med": ("staging_lat_us", "median"),
}
CH_LABEL = {"load_ms": "load time (ms)", "nvme_p99": "NVMe probe P99 (us)",
            "pcie_p99": "PCIe probe P99 (us)", "ssd_p99": "SSD probe P99 (us)",
            "stg_med": "staging median (us)"}
# 两组沿 id 奇偶轴切分——这只是**暴露**信道快/慢放置差的测量轴（Mixtral 上恰好对齐），
# 不是"奇/偶"本身是规律；结果按"两簇(fast/slow)"解读。
ODD = [e for e in EXPERTS if e % 2]
EVEN = [e for e in EXPERTS if e % 2 == 0]


# ---------------------------------------------------------------- 数据加载
def discover_layers() -> list[int]:
    layers = set()
    for p in DATA.glob("L*/E0/results/*_traces.jsonl"):
        m = re.match(r"L(\d+)", p.parent.parent.parent.name)
        if m:
            layers.add(int(m.group(1)))
    return sorted(layers)


def load_traces(layer: int, expert: int) -> list[dict]:
    path = (DATA / f"L{layer:02d}" / f"E{expert}" / "results"
            / f"L{layer:02d}_E{expert}_traces.jsonl")
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def per_repeat(recs: list[dict], field: str, stat: str) -> np.ndarray:
    out = []
    for r in recs:
        v = r.get(field) or []
        if not v:
            out.append(np.nan)
        elif stat == "p99":
            out.append(float(np.percentile(v, 99)))
        else:
            out.append(float(np.median(v)))
    return np.array(out)


def load_ms(recs: list[dict]) -> np.ndarray:
    return np.array([r["load_us"] / 1000.0 for r in recs]) if recs else np.array([])


# ------------------------------------------------------------ 物理磁盘布局
def physical_layout(layer: int, expert: int) -> dict:
    f = ARTIFACTS / "expert_store" / f"layer_{layer:02d}" / f"expert_{expert:02d}.bin"
    try:
        out = subprocess.run(["filefrag", "-e", str(f)],
                             capture_output=True, text=True).stdout
    except FileNotFoundError:
        return {"first_phys_block": None, "n_extents": None, "size_bytes": None}
    exts = re.findall(r"^\s*\d+:\s+\d+\.\.\s*\d+:\s+(\d+)\.\.\s*(\d+):\s+(\d+):",
                      out, re.M)
    first = int(exts[0][0]) if exts else None
    size = f.stat().st_size if f.exists() else None
    return {"first_phys_block": first, "n_extents": len(exts), "size_bytes": size}


# ---------------------------------------------------- 可区分性（成对可分度）
def separability(a: np.ndarray, b: np.ndarray) -> float:
    """两组标量样本的最优单阈值分类准确率（0.5=不可分, 1.0=完全可分）。"""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    vals = np.sort(np.concatenate([a, b]))
    thr = (vals[:-1] + vals[1:]) / 2
    best = 0.5
    for t in thr:
        acc = (np.mean(a < t) + np.mean(b >= t)) / 2
        best = max(best, acc, 1 - acc)
    return best


def group_separability(data: dict, g1: list[int], g2: list[int]) -> float:
    """两组 expert（池化各自 repeat 样本）的可分度。"""
    a = np.concatenate([data[e] for e in g1])
    b = np.concatenate([data[e] for e in g2])
    return separability(a, b)


def pairwise_matrix(data: dict) -> np.ndarray:
    m = np.full((8, 8), np.nan)
    for i, j in combinations(EXPERTS, 2):
        s = separability(data[i], data[j])
        m[i, j] = m[j, i] = s
    np.fill_diagonal(m, 0.5)
    return m


# ---------------------------------------------------------------- 主流程
def build(layers: list[int]):
    table, summary = {}, {}
    for L in layers:
        recs = {e: load_traces(L, e) for e in EXPERTS}
        if any(len(recs[e]) == 0 for e in EXPERTS):
            continue  # 该层未采集完整，跳过
        feats = {}
        for e in EXPERTS:
            row = {"load_ms": load_ms(recs[e])}
            for name, (field, stat) in CHANNELS.items():
                row[name] = per_repeat(recs[e], field, stat)
            row["phys"] = physical_layout(L, e)
            feats[e] = row
        table[L] = feats

        # 汇总
        per_expert = {}
        for e in EXPERTS:
            r = feats[e]
            per_expert[e] = {
                "id_group": "odd" if e % 2 else "even",
                "load_ms": float(np.nanmean(r["load_ms"])),
                **{c: float(np.nanmean(r[c])) for c in CHANNELS},
                "phys": r["phys"],
            }
        contrast, sep_cross, sep_mean = {}, {}, {}
        for key in ["load_ms", *CHANNELS]:
            o = np.mean([per_expert[e][key] for e in ODD])
            ev = np.mean([per_expert[e][key] for e in EVEN])
            contrast[key] = {"odd": float(o), "even": float(ev),
                             "pct_diff": float(100 * (o - ev) / ev)}
            # 组间/整体可分度基于 per-repeat 分布
            data = {e: (feats[e]["load_ms"] if key == "load_ms" else feats[e][key])
                    for e in EXPERTS}
            sep_cross[key] = float(group_separability(data, ODD, EVEN))
            m = pairwise_matrix(data)
            sep_mean[key] = float(np.nanmean(m[~np.eye(8, dtype=bool)]))
        loads = [per_expert[e]["load_ms"] for e in EXPERTS]
        nvme = [per_expert[e]["nvme_p99"] for e in EXPERTS]
        groups = [feats[e]["nvme_p99"][~np.isnan(feats[e]["nvme_p99"])] for e in EXPERTS]
        F, p = stats.f_oneway(*groups)
        summary[L] = {
            "per_expert": per_expert, "group_contrast": contrast,
            "corr_load_nvme_p99": float(np.corrcoef(loads, nvme)[0, 1]),
            "anova_nvme_p99": {"F": float(F), "p": float(p)},
            "sep_two_group": sep_cross, "sep_mean_pairwise": sep_mean,
        }
    return table, summary


# ------------------------------------------------------------------- 画图
def _zscore_within_layer(mat: np.ndarray) -> np.ndarray:
    mu = np.nanmean(mat, axis=1, keepdims=True)
    sd = np.nanstd(mat, axis=1, keepdims=True)
    sd[sd == 0] = 1
    return (mat - mu) / sd


def fig_channel_heatmap(summary: dict, layers: list[int], ch: str):
    """单信道：layer×expert 热图（每层内 z-score，凸显相对结构）。"""
    mat = np.array([[summary[L]["per_expert"][e][ch] for e in EXPERTS] for L in layers])
    z = _zscore_within_layer(mat)
    h = max(4.0, 0.28 * len(layers))
    fig, ax = plt.subplots(figsize=(6.0, h))
    im = ax.imshow(z, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_xticks(range(8))
    ax.set_xticklabels([f"E{e}\n{'o' if e%2 else 'e'}" for e in EXPERTS])
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"L{L:02d}" for L in layers], fontsize=7)
    ax.set_xlabel("expert (e=even, o=odd)")
    ax.set_ylabel("layer")
    ax.set_title(f"{CH_LABEL[ch]}\n(z-scored within each layer)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="z (within layer)")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"channel_{ch}.png", dpi=140)
    plt.close(fig)


def fig_overall(summary: dict, layers: list[int]):
    """整体：各信道的 odd/even 组间可分度逐层曲线 + 平均成对可分度。"""
    chans = ["load_ms", "nvme_p99", "pcie_p99", "ssd_p99", "stg_med"]
    colors = {"load_ms": "#000000", "nvme_p99": "#c0392b", "pcie_p99": "#27ae60",
              "ssd_p99": "#8e44ad", "stg_med": "#e67e22"}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    x = list(range(len(layers)))
    for ch in chans:
        y1 = [summary[L]["sep_two_group"][ch] for L in layers]
        y2 = [summary[L]["sep_mean_pairwise"][ch] for L in layers]
        a1.plot(x, y1, "-o", ms=3, color=colors[ch], label=ch)
        a2.plot(x, y2, "-o", ms=3, color=colors[ch], label=ch)
    for a, ttl in ((a1, "two-group (fast/slow) separability (1-bit discriminability)"),
                   (a2, "mean pairwise separability (8-way individual identity)")):
        a.axhline(0.5, color="gray", ls="--", lw=1)
        a.set_ylim(0.45, 1.02)
        a.set_ylabel("separability")
        a.set_title(ttl)
        a.grid(alpha=0.3)
    a1.legend(ncol=5, fontsize=9, loc="upper center")
    a2.set_xticks(x)
    a2.set_xticklabels([f"{L:02d}" for L in layers], fontsize=7)
    a2.set_xlabel("layer")
    fig.suptitle("Per-layer side-channel signal strength (all channels)", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(OUT / "figures" / "overall_signal.png", dpi=140)
    plt.close(fig)


def top_signal_layers(summary: dict, layers: list[int], k: int = 3) -> list[int]:
    return sorted(layers, key=lambda L: summary[L]["sep_two_group"]["nvme_p99"],
                  reverse=True)[:k]


def fig_proxy(table: dict, summary: dict, layers: list[int]):
    sel = top_signal_layers(summary, layers)
    fig, axes = plt.subplots(1, len(sel), figsize=(4.4 * len(sel), 4.2), squeeze=False)
    for ax, L in zip(axes[0], sel):
        agg = table[L]
        for e in EXPERTS:
            x = np.nanmean(agg[e]["load_ms"]); y = np.nanmean(agg[e]["nvme_p99"])
            ax.scatter(x, y, c="#c0392b" if e % 2 else "#2471a3", s=70, zorder=3)
            ax.annotate(f"E{e}", (x, y), xytext=(4, 4),
                        textcoords="offset points", fontsize=8)
        r = summary[L]["corr_load_nvme_p99"]
        ax.set_title(f"Layer {L}   r={r:+.2f}")
        ax.set_xlabel("expert load time (ms)"); ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("NVMe probe P99 (us)")
    red = plt.Line2D([], [], marker="o", color="#c0392b", ls="", label="odd")
    blue = plt.Line2D([], [], marker="o", color="#2471a3", ls="", label="even")
    fig.legend(handles=[red, blue], loc="upper center", ncol=2, frameon=False)
    fig.suptitle("NVMe signal is a proxy for load speed (top-signal layers)")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(OUT / "figures" / "proxy_load_vs_nvme.png", dpi=140)
    plt.close(fig)


def fig_distinguish(table: dict, summary: dict, layers: list[int]):
    sel = top_signal_layers(summary, layers)
    fig, axes = plt.subplots(1, len(sel), figsize=(4.4 * len(sel), 4.4), squeeze=False)
    im = None
    for ax, L in zip(axes[0], sel):
        data = {e: table[L][e]["nvme_p99"] for e in EXPERTS}
        m = pairwise_matrix(data)
        im = ax.imshow(m, vmin=0.5, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(8)); ax.set_yticks(range(8))
        ax.set_xticklabels([f"E{e}" for e in EXPERTS]); ax.set_yticklabels([f"E{e}" for e in EXPERTS])
        ax.set_title(f"Layer {L}")
        for i in range(8):
            for j in range(8):
                ax.text(j, i, f"{m[i,j]:.2f}", ha="center", va="center",
                        fontsize=6, color="w" if m[i, j] < 0.8 else "k")
    fig.colorbar(im, ax=axes, fraction=0.025, label="pairwise separability")
    fig.suptitle("Pairwise expert separability on NVMe P99 (top-signal layers)")
    fig.savefig(OUT / "figures" / "distinguishability.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    layers = [L for L in discover_layers()]
    table, summary = build(layers)
    layers = sorted(summary)  # 只保留采集完整的层
    if not layers:
        print("No complete layers found."); return
    print(f"Analyzing {len(layers)} layers: {layers}")

    res = {"layers": layers, "summary": summary}
    (OUT / "results" / "whitebox_summary.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False))

    for ch in ["load_ms", *CHANNELS]:
        fig_channel_heatmap(summary, layers, ch)
    fig_overall(summary, layers)
    fig_proxy(table, summary, layers)
    fig_distinguish(table, summary, layers)

    # 速览：按 nvme 两簇可分度排序，列出携带 1-bit 的层
    print("\nPer-layer two-group (fast/slow) separability (nvme_p99), sorted:")
    for L in sorted(layers, key=lambda L: summary[L]["sep_two_group"]["nvme_p99"],
                    reverse=True):
        s = summary[L]
        print(f"  L{L:02d}  sep={s['sep_two_group']['nvme_p99']:.3f}  "
              f"corr(load,nvme)={s['corr_load_nvme_p99']:+.2f}  "
              f"nvme group Δ={s['group_contrast']['nvme_p99']['pct_diff']:+5.1f}%  "
              f"ANOVA p={s['anova_nvme_p99']['p']:.1e}")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
