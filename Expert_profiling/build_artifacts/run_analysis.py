#!/usr/bin/env python3
"""在 build_artifacts/data（重建后重新采集的数据）上跑分析 01，并与原数据结果做老/新对比。

- 不改动 experiments/ 下的脚本：import 它们的模块，重定向 ROOT→build_artifacts/data、OUT→build_artifacts/analysis/。
- 老/新对比读 experiments/01/results 的旧 json 与新生成的 json（验证重打包=新放置时，快/慢方向会随之变）。

用法： .venv/bin/python build_artifacts/run_analysis.py
"""
from __future__ import annotations
import json, sys, traceback
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parents[1]
DATA = P / "build_artifacts" / "data"
AN = P / "build_artifacts" / "analysis"


def stage(title, fn):
    print(f"\n{'='*70}\n{title}\n{'='*70}", flush=True)
    try:
        fn()
    except Exception:
        traceback.print_exc()


def run_01():
    sys.path.insert(0, str(P / "experiments/01_whitebox_profiling/src"))
    import whitebox_profiling as wp
    wp.ROOT = DATA
    wp.OUT = AN / "01_whitebox"
    (wp.OUT / "results").mkdir(parents=True, exist_ok=True)
    (wp.OUT / "figures").mkdir(parents=True, exist_ok=True)
    wp.main()


def load_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def compare():
    print(f"\n{'='*70}\n老/新放置对比（original root data  vs  build_artifacts/data）\n{'='*70}")

    # ---- 01: 逐层 nvme 两簇(fast/slow)可分度 + 快/慢方向 ----
    old = load_json(P / "experiments/01_whitebox_profiling/results/whitebox_summary.json")
    new = load_json(AN / "01_whitebox/results/whitebox_summary.json")
    if old and new:
        os_, ns_ = old["summary"], new["summary"]
        Ls = sorted(set(map(int, os_)) & set(map(int, ns_)))
        sep_o = [os_[str(L)]["sep_two_group"]["nvme_p99"] for L in Ls]
        sep_n = [ns_[str(L)]["sep_two_group"]["nvme_p99"] for L in Ls]
        dir_o = [np.sign(os_[str(L)]["group_contrast"]["nvme_p99"]["pct_diff"]) for L in Ls]
        dir_n = [np.sign(ns_[str(L)]["group_contrast"]["nvme_p99"]["pct_diff"]) for L in Ls]
        agree = np.mean([a == b for a, b in zip(dir_o, dir_n)])
        r = np.corrcoef(sep_o, sep_n)[0, 1]
        print("\n[01] nvme 两簇(fast/slow)可分度：")
        print(f"  旧 mean sep={np.mean(sep_o):.3f}  新 mean sep={np.mean(sep_n):.3f}")
        print(f"  逐层 sep 相关 r = {r:+.2f}")
        print(f"  快/慢方向符号一致率 = {100*agree:.0f}%  （同放置应≈100%；换放置预期下降）")
        print("  逐层(sep旧→新, 方向旧/新):")
        for L, so, sn, do, dn in zip(Ls, sep_o, sep_n, dir_o, dir_n):
            flag = "" if do == dn else "  ← 方向翻转"
            print(f"    L{L:02d}  {so:.3f}→{sn:.3f}  dir {int(do):+d}/{int(dn):+d}{flag}")
    else:
        print("\n[01] 旧或新 summary 缺失，跳过对比")

    print("\n说明：加载时序的快/慢方向由 expert 文件在 SSD 的物理放置决定（FINDINGS §4）；"
          "重打包=新放置，故方向/幅度与旧数据不同属预期，而非错误。")


if __name__ == "__main__":
    stage("01 whitebox profiling on build_artifacts/data", run_01)
    compare()
    print(f"\nSaved analysis -> {AN}")
