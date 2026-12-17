#!/usr/bin/env python3
"""采集五个 MoE 模型在两种部署下的独立 NVMe/PCIe 探针轨迹（受害者为各模型的真实推理）。

攻击者文件只含探针自身的时间戳与延迟。运行时事件（路由/阶段/缓存容量/真值）单独写入
`results/<model>/oracle/`，仅供事后评分，**绝不被推断阶段读取**。

用法：
  .venv/bin/python probe_e2e/capture.py --model <mixtral|qwen|olmoe|deepseek|granite>
两种部署 = host_cap 0（两级 SSD→GPU）与该模型的三级 host_cap（见 common/run_model_both.MODELS）。
需该模型的 model_src/expert_store 已就位（Mixtral 用 Expert_profiling/artifacts）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEVA = HERE.parent
PROJECT = TEVA.parent / "Expert_profiling"
sys.path.insert(0, str(PROJECT / "src"))       # DualProbe
sys.path.insert(0, str(TEVA / "common"))        # 各模型 loader + PROMPTS
sys.path.insert(0, str(HERE))                   # probe_recover.EXP_DIR
from dual_probe import DualProbe
from probe_recover import EXP_DIR
from run_model_both import MODELS, PROMPTS, OUTPUT_TOKENS  # MODELS: key->(loader, expdir, hc)


def make_probe_file(path: Path, size_mib: int) -> None:
    """在同一块 SSD 上落一个攻击者自有的实心文件（稀疏块不可用于下盘探针）。"""
    target = size_mib * 1024 * 1024
    if path.exists() and path.stat().st_size >= target and path.stat().st_blocks * 512 >= target:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    block = bytes(8 * 1024 * 1024)
    with path.open("wb", buffering=0) as f:
        for _ in range(target // len(block)):
            f.write(block)
        f.flush()
        os.fsync(f.fileno())
    if path.stat().st_blocks * 512 < target:
        raise RuntimeError(f"Probe file has sparse/unwritten extents: {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--host-caps", nargs="+", type=int,
                    help="默认 [0, 该模型三级 cap]；两种部署")
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--prompt-indices", nargs="+", type=int,
                    help="指定 prompt 下标（0..len(PROMPTS)-1）；覆盖 --prompts")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--output-tokens", type=int, default=OUTPUT_TOKENS)
    ap.add_argument("--probe-file-mib", type=int, default=512)
    ap.add_argument("--pcie-bytes", type=int, default=65536,
                    help="探针单次 H2D 拷贝字节；加大可放大对受害者 H2D 的带宽争用(小专家信号弱时)")
    ap.add_argument("--nvme-bytes", type=int, default=4096,
                    help="探针单次 SSD 读字节(需 4096 对齐，O_DIRECT)")
    ap.add_argument("--pcie-period-us", type=float, default=500)
    ap.add_argument("--nvme-period-us", type=float, default=500)
    ap.add_argument("--lead-s", type=float, default=0.5)
    ap.add_argument("--tail-s", type=float, default=0.3)
    args = ap.parse_args()
    if args.output_tokens < 2 or args.probe_file_mib < 8:
        ap.error("output-tokens must be >=2 and probe-file-mib >=8")
    prompt_indices = args.prompt_indices if args.prompt_indices is not None else list(range(args.prompts))
    if any(i < 0 or i >= len(PROMPTS) for i in prompt_indices):
        ap.error(f"prompt indices must be 0..{len(PROMPTS)-1}")

    loader, _expdir, model_hc = MODELS[args.model]
    host_caps = args.host_caps if args.host_caps is not None else [0, model_hc]

    model_results = HERE / EXP_DIR[args.model]         # 一个模型一个实验文件夹(exp1_mixtral…)
    attacker_dir = model_results / "attacker"
    oracle_dir = model_results / "oracle"
    attacker_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = oracle_dir / "manifest.json"
    if manifest_path.exists() and not args.append:
        ap.error(f"{manifest_path} exists; use --append or move prior results")
    probe_file = HERE / "probe_file.bin"               # 跨模型共用同一自有探针文件
    make_probe_file(probe_file, args.probe_file_mib)

    print(f"Building {args.model} runtime...", flush=True)
    rt, truth = loader()

    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "model": args.model, "truth": truth, "gpu_cap": 1,
        "deployments": {"2tier": 0, "3tier": model_hc},
        "probe_config": {"pcie_period_us": args.pcie_period_us,
                         "nvme_period_us": args.nvme_period_us,
                         "pcie_bytes": args.pcie_bytes, "nvme_bytes": args.nvme_bytes,
                         "probe_file_mib": args.probe_file_mib}, "runs": []}
    with DualProbe(probe_file, pcie_bytes=args.pcie_bytes, nvme_bytes=args.nvme_bytes,
                   pcie_period_us=args.pcie_period_us,
                   nvme_period_us=args.nvme_period_us, max_window_s=1800) as probes:
        for cap in host_caps:
            rt.host_capacity_per_layer = cap
            for pi in prompt_indices:
                prompt = PROMPTS[pi]
                rid = f"run_{len(manifest['runs']):03d}"
                rt.reset(gpu=True, host=True)
                ids = rt.tokenizer(prompt, return_tensors="pt").input_ids
                print(f"{rid}: host_cap={cap}, prompt={pi}, tokens={args.output_tokens}", flush=True)
                attacker, run = probes.run(
                    rid, lambda ids=ids: rt.run_ids(ids, output_tokens=args.output_tokens,
                                                    record_oracle=True),
                    lead_s=args.lead_s, tail_s=args.tail_s)
                np.savez_compressed(attacker_dir / f"{rid}.npz",
                                    pcie_t_ns=np.asarray(attacker["pcie_t_ns"], dtype=np.int64),
                                    pcie_lat_us=np.asarray(attacker["pcie_lat_us"], dtype=np.float32),
                                    nvme_t_ns=np.asarray(attacker["nvme_t_ns"], dtype=np.int64),
                                    nvme_lat_us=np.asarray(attacker["nvme_lat_us"], dtype=np.float32))
                # 攻击者文件里没有 prompt、容量或运行时时间戳。
                oracle = {"id": rid, "model": args.model, "host_cap": cap, "prompt_idx": pi,
                          "regime_truth": "2tier" if cap == 0 else "3tier", "truth": truth,
                          "n_input_tokens": int(ids.shape[1]), "output_tokens": args.output_tokens,
                          "start_ns": run["start_ns"], "end_ns": run["end_ns"],
                          "prefill_end_ns": run.get("prefill_end_ns"),
                          "step_end_ns": run["step_end_ns"],  # 各 runtime 都提供；gpu_hits/misses 仅 Mixtral 有
                          "gpu_hits": run.get("gpu_hits"), "gpu_misses": run.get("gpu_misses"),
                          "events": run["events"]}
                (oracle_dir / f"{rid}.json").write_text(json.dumps(oracle))
                dur_ms = run.get("duration_ms", (run["end_ns"] - run["start_ns"]) / 1e6)
                manifest["runs"].append({"id": rid, "host_cap": cap, "prompt_idx": pi,
                                         "duration_s": round(dur_ms / 1000, 2),
                                         "n_oracle_h2d": sum(e["source"] != "gpu" for e in run["events"]),
                                         "n_oracle_nvme": sum(e["source"] == "nvme" for e in run["events"])})
                manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=float))
                print(f"  captured pcie={len(attacker['pcie_t_ns'])}, nvme={len(attacker['nvme_t_ns'])}; "
                      f"oracle H2D={manifest['runs'][-1]['n_oracle_h2d']}, "
                      f"NVMe={manifest['runs'][-1]['n_oracle_nvme']}", flush=True)


if __name__ == "__main__":
    main()
