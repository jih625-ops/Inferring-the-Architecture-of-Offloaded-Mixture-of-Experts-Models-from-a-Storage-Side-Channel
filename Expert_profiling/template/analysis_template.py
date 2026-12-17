#!/usr/bin/env python3
"""模板：读 per-(layer,expert) traces.jsonl 做一个分析 + 出图 + 存 json。

不需要模型/GPU，只读 jsonl —— 可直接在已采好的数据上跑通，作为新分析实验的起点。
复制到 experiments/NN_*/src/ 后改 METRIC / 画图逻辑即可。
输出约定（与 experiments/0X 一致）：results/<name>.json + figures/<name>.png

示例分析：每层把 expert 切成两组、算某信道指标之差（两簇 fast/slow 信号；示例用 id 奇偶做分组轴）。

运行： .venv/bin/python template/analysis_template.py --data-root . --metric nvme_lat_us
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def load_traces(data_root, layer, expert):
    fp = (Path(data_root) / f"L{layer:02d}" / f"E{expert}" / "results"
          / f"L{layer:02d}_E{expert}_traces.jsonl")
    return [json.loads(l) for l in open(fp)] if fp.exists() else []


def channel_p99(row, lat_key):
    """某信道延迟的 P99（us）。lat_key ∈ {pcie_lat_us, nvme_lat_us, staging_lat_us, ssd_lat_us}。"""
    v = np.asarray(row.get(lat_key, []), float)
    return float(np.percentile(v, 99)) if v.size else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "raw_traces"))
    ap.add_argument("--layers", type=int, nargs="+", default=list(range(32)))
    ap.add_argument("--experts", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--metric", default="nvme_lat_us")     # TODO 换信道
    ap.add_argument("--name", default="template_analysis")
    args = ap.parse_args()

    # 每个 (layer,expert) 取该指标在 repeat 上的均值 → grid[layer, expert]
    grid = np.full((len(args.layers), len(args.experts)), np.nan)
    for i, L in enumerate(args.layers):
        for j, e in enumerate(args.experts):
            rows = load_traces(args.data_root, L, e)
            if rows:
                grid[i, j] = np.nanmean([channel_p99(r, args.metric) for r in rows])

    # 示例：每层两组均值差（两簇 fast/slow 信号；示例沿 id 奇偶轴切分，真分析换成你的判据）
    group_diff = np.nanmean(grid[:, 1::2], axis=1) - np.nanmean(grid[:, ::2], axis=1)

    out_dir = ROOT / "template" / "_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.name}.json").write_text(json.dumps(
        {"metric": args.metric, "layers": args.layers,
         "two_group_diff": group_diff.tolist()}, indent=2))

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(args.layers, group_diff)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("layer"); ax.set_ylabel(f"{args.metric}  group Δ")
    ax.set_title(f"two-group (fast/slow) signal per layer ({args.metric})")
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.name}.png", dpi=120)
    print(f"wrote {out_dir/(args.name+'.json')}\nwrote {out_dir/(args.name+'.png')}")


if __name__ == "__main__":
    main()
