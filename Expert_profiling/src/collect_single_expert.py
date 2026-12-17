"""Collect side-channel traces for a single expert under controlled cold-load conditions.

Usage:
    python collect_single_expert.py --layer 31 --expert 5 --repeats 20

For each repeat:
  1. Reset all caches (GPU + host) -> cold start
  2. Start all 4 side-channel probes (PCIe, NVMe, Staging LLC, SSD identity)
  3. Wait 50ms lead time (baseline measurement window)
  4. Load the target expert (triggers NVMe read + H2D copy)
  5. Wait 50ms tail time (post-load baseline)
  6. Stop all probes, record timestamps and latencies

Output:
  results/L{layer}_E{expert}_traces.jsonl  — one JSON record per repeat
"""
from __future__ import annotations

import argparse
import json, os, sys, time, threading, mmap, random, uuid
from pathlib import Path

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mixtral_runtime import MixtralOffloadRuntime
from pcie_probe import CppProbe
from nvme_probe import NvmeProbe
from staging_probe import StagingProbe

SETTLE_S = 0.3
PROBE_LEAD_S = 0.05
PROBE_TAIL_S = 0.05


def ssd_probe_loop(stop_event, results_list, probe_file, period_us=200):
    fd = os.open(str(probe_file), os.O_RDONLY | os.O_DIRECT)
    buf = mmap.mmap(-1, 4096)
    view = memoryview(buf)
    nblocks = os.stat(str(probe_file)).st_size // 4096
    rng = random.Random(123)
    while not stop_event.is_set():
        offset = rng.randrange(nblocks) * 4096
        t0 = time.perf_counter_ns()
        os.preadv(fd, [view], offset)
        t1 = time.perf_counter_ns()
        results_list.append((t0, (t1 - t0) / 1000.0))
        time.sleep(period_us / 1e6)
    view.release()
    buf.close()
    os.close(fd)


def collect_one_load(runtime, layer_idx, expert_id, pcie, nvme_probe, staging_probe, probe_file):
    expert_layer = runtime.experts[layer_idx]
    expert_layer.reset()

    staging_probe.begin_window(uuid.uuid4().hex)
    t_stg = threading.Thread(target=staging_probe.sample_loop, daemon=True)
    t_stg.start()
    nvme_probe.begin_window(uuid.uuid4().hex)
    pcie.begin_window(uuid.uuid4().hex)

    ssd_data = []
    ssd_stop = threading.Event()
    t_ssd = threading.Thread(target=ssd_probe_loop, args=(ssd_stop, ssd_data, probe_file, 200), daemon=True)
    t_ssd.start()

    time.sleep(PROBE_LEAD_S)

    t_load_start = time.perf_counter_ns()
    _tensor = expert_layer.get(expert_id)
    torch.cuda.synchronize()
    t_load_end = time.perf_counter_ns()

    time.sleep(PROBE_TAIL_S)

    pcie_data = pcie.end_window()
    nvme_data = nvme_probe.end_window()
    staging_data = staging_probe.end_window()
    t_stg.join(timeout=2)
    ssd_stop.set()
    t_ssd.join(timeout=2)

    return {
        "layer": layer_idx, "expert_id": expert_id,
        "load_us": (t_load_end - t_load_start) / 1000.0,
        "load_start_ns": t_load_start, "load_end_ns": t_load_end,
        "pcie_t_ns": pcie_data["t_ns"], "pcie_lat_us": pcie_data["lat_us"],
        "nvme_t_ns": nvme_data["t_ns"], "nvme_lat_us": nvme_data["lat_us"],
        "staging_t_ns": staging_data["t_ns"], "staging_lat_us": staging_data["lat_us"],
        "ssd_t_ns": [int(s[0]) for s in ssd_data],
        "ssd_lat_us": [float(s[1]) for s in ssd_data],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, required=True, choices=[0, 15, 31])
    parser.add_argument("--expert", type=int, required=True, choices=range(8))
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()

    key = f"L{args.layer:02d}_E{args.expert}"
    out_dir = ROOT / "raw_traces" / f"L{args.layer:02d}" / f"E{args.expert}" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Collecting {key}: {args.repeats} cold-load repeats")

    runtime = MixtralOffloadRuntime(PROJECT_ROOT, gpu_capacity_per_layer=2)
    staging_addr = runtime.staging.data_ptr()
    staging_size = runtime.layout["file_bytes"]
    probe_file = PROJECT_ROOT / "artifacts" / "probe_file.bin"

    pcie = CppProbe(probe_bytes=65536, period_us=500, max_window_s=60, timeout_s=120)
    nvme_probe = NvmeProbe(probe_file, block=4096, period_us=500)
    staging_probe = StagingProbe(staging_addr, staging_size, sample_sets=32, period_us=100)
    pcie.open()
    nvme_probe.__enter__()

    traces = []
    for rep in range(args.repeats):
        time.sleep(SETTLE_S)
        trace = collect_one_load(runtime, args.layer, args.expert, pcie, nvme_probe, staging_probe, probe_file)
        trace["repeat"] = rep
        traces.append(trace)
        load_ms = trace["load_us"] / 1000
        print(f"  repeat {rep+1}/{args.repeats}: load={load_ms:.1f}ms", flush=True)

    nvme_probe.__exit__(None, None, None)
    pcie.close()
    staging_probe.close()

    out_path = out_dir / f"{key}_traces.jsonl"
    with open(out_path, "w") as f:
        for t in traces:
            f.write(json.dumps(t) + "\n")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
