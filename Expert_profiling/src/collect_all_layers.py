#!/usr/bin/env python3
"""批量 per-expert 采集：一次构建 runtime，循环采集 (layer × expert × repeat)。

相比 collect_single_expert.py 每个 (layer,expert) 新建一次进程/runtime，这里复用同一个
runtime 和同一组探针跑完所有层，避免 256 次 model init，并让跨层比较处于完全相同的条件下。

用法：
  .venv/bin/python src/collect_all_layers.py                  # 全 32 层 × 8 expert × 20 repeat
  .venv/bin/python src/collect_all_layers.py --layers 1 2 3 --repeats 2   # 子集/冒烟
  .venv/bin/python src/collect_all_layers.py --shuffle        # 打乱 (layer,expert) 采集顺序
  .venv/bin/python src/collect_all_layers.py --skip-existing  # 跳过已有 jsonl 的 (layer,expert)

输出：每个 raw_traces/L{layer:02d}/E{expert}/results/L{layer}_E{expert}_traces.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

# 复用单 expert 脚本里的采集核心与常量（collect_one_load / ssd_probe_loop / 探针类 / 路径）
import collect_single_expert as single
from collect_single_expert import (
    ROOT, PROJECT_ROOT, collect_one_load,
    CppProbe, NvmeProbe, StagingProbe, MixtralOffloadRuntime,
    SETTLE_S,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=list(range(32)))
    ap.add_argument("--experts", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--shuffle", action="store_true",
                    help="打乱 (layer,expert) 采集顺序，消除采集次序对缓存的系统性影响")
    ap.add_argument("--skip-existing", action="store_true",
                    help="跳过已存在 traces.jsonl 的 (layer,expert)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-root", type=str, default=str(ROOT / "raw_traces"),
                    help="输出根目录（默认项目根；打乱重采时可指向独立文件夹）")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    probe_file = PROJECT_ROOT / "artifacts" / "probe_file.bin"

    # 任务清单
    jobs = [(L, e) for L in args.layers for e in args.experts]
    if args.skip_existing:
        jobs = [(L, e) for (L, e) in jobs
                if not (out_root / f"L{L:02d}" / f"E{e}" / "results" /
                        f"L{L:02d}_E{e}_traces.jsonl").exists()]
    if args.shuffle:
        random.Random(args.seed).shuffle(jobs)

    print(f"Building runtime (one-time) ...", flush=True)
    t0 = time.perf_counter()
    runtime = MixtralOffloadRuntime(PROJECT_ROOT, gpu_capacity_per_layer=2)
    print(f"  runtime ready in {time.perf_counter()-t0:.1f}s", flush=True)

    # 探针只建一次，全程复用
    pcie = CppProbe(probe_bytes=65536, period_us=500, max_window_s=60, timeout_s=120)
    nvme_probe = NvmeProbe(probe_file, block=4096, period_us=500)
    staging_addr = runtime.staging.data_ptr()
    staging_size = runtime.layout["file_bytes"]
    staging_probe = StagingProbe(staging_addr, staging_size, sample_sets=32, period_us=100)
    pcie.open()
    nvme_probe.__enter__()

    total = len(jobs)
    print(f"Collecting {total} (layer,expert) jobs × {args.repeats} repeats"
          f"{' [shuffled]' if args.shuffle else ''}", flush=True)
    t_start = time.perf_counter()
    try:
        for ji, (L, e) in enumerate(jobs):
            traces = []
            for rep in range(args.repeats):
                time.sleep(SETTLE_S)
                tr = collect_one_load(runtime, L, e, pcie, nvme_probe,
                                      staging_probe, probe_file)
                tr["repeat"] = rep
                traces.append(tr)
            out_dir = out_root / f"L{L:02d}" / f"E{e}" / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"L{L:02d}_E{e}_traces.jsonl"
            with open(out_path, "w") as f:
                for t in traces:
                    f.write(json.dumps(t) + "\n")
            mean_load = sum(t["load_us"] for t in traces) / len(traces) / 1000
            elapsed = time.perf_counter() - t_start
            eta = elapsed / (ji + 1) * (total - ji - 1)
            print(f"  [{ji+1:3d}/{total}] L{L:02d}_E{e}  "
                  f"load={mean_load:5.2f}ms  elapsed={elapsed/60:4.1f}m  eta={eta/60:4.1f}m",
                  flush=True)
    finally:
        nvme_probe.__exit__(None, None, None)
        pcie.close()
        staging_probe.close()
    print(f"Done in {(time.perf_counter()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
