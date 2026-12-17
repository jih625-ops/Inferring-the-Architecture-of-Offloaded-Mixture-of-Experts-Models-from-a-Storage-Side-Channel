#!/usr/bin/env python3
"""Render one short probe window with oracle transfer windows for visual audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run_000")
    ap.add_argument("--duration-ms", type=float, default=220)
    ap.add_argument("--anchor-source", choices=["nvme", "host"], default="nvme")
    args = ap.parse_args()
    root = HERE / "results"
    with np.load(root / "attacker" / f"{args.run}.npz") as raw:
        trace = {k: raw[k] for k in raw.files}
    oracle = json.loads((root / "oracle" / f"{args.run}.json").read_text())
    first = next(e for e in oracle["events"] if e["source"] == args.anchor_source)
    start = (first["nvme_read_start_ns"] if args.anchor_source == "nvme"
             else first["h2d_start_ns"]) - 5_000_000
    end = start + int(args.duration_ms * 1e6)
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, constrained_layout=True)
    for ax, channel, color in zip(axes, ("nvme", "pcie"), ("tab:blue", "tab:orange")):
        t = trace[f"{channel}_t_ns"]
        lat = trace[f"{channel}_lat_us"]
        mask = (t >= start) & (t <= end)
        ax.plot((t[mask] - start) / 1e6, lat[mask], color=color, lw=0.8,
                marker=".", markersize=2, label="attacker probe latency")
        for row in oracle["events"]:
            if channel == "nvme" and row["source"] != "nvme":
                continue
            if channel == "pcie" and row["source"] == "gpu":
                continue
            prefix = "nvme_read" if channel == "nvme" else "h2d"
            a, b = row[f"{prefix}_start_ns"], row[f"{prefix}_end_ns"]
            if a is not None and start <= a <= end:
                ax.axvspan((a - start) / 1e6, (b - start) / 1e6,
                           color="tab:green", alpha=0.16,
                           label="oracle transfer window" if not any(p.get_label() == "oracle transfer window"
                                                            for p in ax.patches) else None)
        ax.set_yscale("log")
        ax.set_ylabel(f"{channel.upper()} latency (µs)")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time since displayed window start (ms)")
    fig.suptitle(f"{args.run}: independent probe samples and scoring-only oracle windows")
    target = root / "figures" / f"{args.run}_{args.anchor_source}_probe_overlay.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160)
    print(target)


if __name__ == "__main__":
    main()
