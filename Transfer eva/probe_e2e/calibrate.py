#!/usr/bin/env python3
"""Measure H2D bandwidth using only an attacker-owned pinned-memory copy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()
    size = args.mib * 1024 * 1024
    source = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    target = torch.empty(size, dtype=torch.uint8, device="cuda")
    source.fill_(123)
    for _ in range(5):
        target.copy_(source, non_blocking=True)
        torch.cuda.synchronize()
    durations = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        target.copy_(source, non_blocking=True)
        torch.cuda.synchronize()
        durations.append((perf_counter_ns() - start) / 1e6)
    median_ms = float(np.median(durations))
    result = {"method": "attacker-owned pinned CPU -> GPU copy", "bytes": size,
              "repeats": args.repeats, "duration_ms_median": median_ms,
              "bandwidth_bytes_per_ms": size / median_ms,
              "duration_ms_p10_p90": np.percentile(durations, [10, 90]).tolist()}
    path = HERE / "calibration.json"   # 攻击者自标定带宽，跨模型共用（与模型无关）
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(f"{median_ms:.3f} ms per {args.mib} MiB, {size / median_ms / 1e6:.2f} GB/s; saved {path}")


if __name__ == "__main__":
    main()
