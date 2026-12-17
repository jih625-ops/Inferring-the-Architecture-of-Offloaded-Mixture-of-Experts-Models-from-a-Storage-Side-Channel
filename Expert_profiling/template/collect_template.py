#!/usr/bin/env python3
"""模板：per-(layer,expert) 冷加载采集。

复制到 experiments/NN_your_experiment/src/ 后按 TODO 改。它构建一次 offload runtime +
三个探针并全程复用，循环采集 (layer × expert × repeat)，每个 (layer,expert) 写一个 jsonl
（每行一次 cold-load，含 load 时间 + 4 信道延迟）。

核心 API 来自 ../src（见 collect_single_expert.py / collect_all_layers.py）：
  MixtralOffloadRuntime(PROJECT_ROOT, gpu_capacity_per_layer=2)
  collect_one_load(runtime, layer, expert, pcie, nvme_probe, staging_probe, probe_file)
      -> {layer, expert_id, load_us, load_start_ns, load_end_ns,
          pcie_t_ns/lat_us, nvme_t_ns/lat_us, staging_t_ns/lat_us, ssd_t_ns/lat_us}

运行： .venv/bin/python template/collect_template.py --layers 0 15 31 --experts 0 1 --repeats 20
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # 项目根 Expert_profiling/
sys.path.insert(0, str(ROOT / "src"))               # 让下面的 import 找到真实采集模块

import torch  # noqa: F401  (runtime 需要)
from collect_single_expert import (
    collect_one_load, CppProbe, NvmeProbe, StagingProbe,
    MixtralOffloadRuntime, SETTLE_S,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 15, 31])      # TODO
    ap.add_argument("--experts", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out-root", default=str(ROOT / "template" / "_out"))     # TODO 换输出目录
    args = ap.parse_args()

    probe_file = ROOT / "artifacts" / "probe_file.bin"   # 探针读自己的文件，不碰受害方数据
    out_root = Path(args.out_root)

    # 1) runtime 只建一次（每层 GPU 只放 2 个 expert → 其余强制从 NVMe 冷加载）
    runtime = MixtralOffloadRuntime(ROOT, gpu_capacity_per_layer=2)

    # 2) 三个探针只建一次，全程复用（用户态，O_DIRECT，不需要 root）
    pcie = CppProbe(probe_bytes=65536, period_us=500, max_window_s=60, timeout_s=120)
    nvme_probe = NvmeProbe(probe_file, block=4096, period_us=500)
    staging_probe = StagingProbe(runtime.staging.data_ptr(),
                                 runtime.layout["file_bytes"],
                                 sample_sets=32, period_us=100)

    # 3) 采集循环
    for L in args.layers:
        for e in args.experts:
            rows = []
            for _ in range(args.repeats):
                time.sleep(SETTLE_S)                 # 静置，削弱上一次残留
                rows.append(collect_one_load(runtime, L, e, pcie,
                                             nvme_probe, staging_probe, probe_file))
            out = out_root / f"L{L:02d}" / f"E{e}" / "results"
            out.mkdir(parents=True, exist_ok=True)
            fp = out / f"L{L:02d}_E{e}_traces.jsonl"
            with open(fp, "w") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            print(f"  wrote {fp} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
