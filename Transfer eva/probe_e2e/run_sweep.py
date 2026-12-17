#!/usr/bin/env python3
"""探针端到端全量跑：五个模型 × 两种部署，仅凭攻击者探针完成黑盒恢复。

每个模型依次：① 从 HF 缓存落 model_src（Mixtral 用 Expert_profiling/artifacts，免此步）
→ ② pack 成 NVMe 卸载 expert_store → ③ capture 两部署(host_cap 0 / 该模型三级 cap)的
双探针轨迹（record_oracle 只写隔离 oracle）→ ④ analyze infer（只读攻击者）→ ⑤ score（读 oracle 评分）
→ ⑥ 删除 model_src/expert_store 腾盘（攻击者 NPZ + oracle 保留，可随时重跑 infer/score）。

用法： .venv/bin/python probe_e2e/run_sweep.py [--prompts N] [--models m1 m2 ...] [--keep-weights]
"""
from __future__ import annotations
import argparse, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEVA = HERE.parent
CROSS = TEVA / "crossmodel"
PY = str(TEVA / ".venv/bin/python")

# model key -> (crossmodel exp dir, HF repo_id, pack script, expert_store 名)。Mixtral 走 PROJECT，免下载/打包。
PROVISION = {
    "qwen":     ("exp2_qwen",     "Qwen/Qwen1.5-MoE-A2.7B",            "pack_qwen.py",     "expert_store_qwen"),
    "olmoe":    ("exp3_olmoe",    "allenai/OLMoE-1B-7B-0924",          "pack_olmoe.py",    "expert_store_olmoe"),
    "deepseek": ("exp4_deepseek", "deepseek-ai/DeepSeek-V2-Lite",      "pack_deepseek.py", "expert_store_deepseek"),
    "granite":  ("exp5_granite",  "ibm-granite/granite-3.0-3b-a800m-base", "pack_granite.py", "expert_store_granite"),
}
ALL = ["mixtral", "qwen", "olmoe", "deepseek", "granite"]
LOG = HERE / "sweep.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def run(cmd: list[str], **kw) -> int:
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd, **kw).returncode


def provision(key: str) -> bool:
    expdir, repo, pack, store = PROVISION[key]
    exp = CROSS / expdir
    src = exp / "model_src"
    from huggingface_hub import snapshot_download
    if not (src / "config.json").exists():
        log(f"[{key}] snapshot {repo} -> {src} (from cache)")
        src.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo, local_dir=str(src),
                          allow_patterns=["*.safetensors", "*.json", "*.txt", "tokenizer*",
                                          "merges*", "vocab*", "*.model"])
    if not (exp / store / "layout.json").exists():
        rc = run([PY, str(exp / "src" / pack)])
        if rc != 0:
            log(f"[{key}] PACK FAILED rc={rc}"); return False
    else:
        log(f"[{key}] expert_store 已就位，跳过 pack")
    return True


def cleanup(key: str) -> None:
    expdir, _repo, _pack, store = PROVISION[key]
    exp = CROSS / expdir
    for p in (exp / "model_src", exp / store):
        if p.exists():
            log(f"[{key}] rm {p}")
            shutil.rmtree(p, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--models", nargs="+", default=ALL)
    ap.add_argument("--pcie-period-us", type=float, default=50)   # 细周期配合连续性检测，适配小专家短事件
    ap.add_argument("--nvme-period-us", type=float, default=50)
    ap.add_argument("--keep-weights", action="store_true", help="跑完不删 model_src/expert_store")
    args = ap.parse_args()

    done, failed = [], []
    for key in args.models:
        t0 = time.time()
        log(f"==================== {key} ====================")
        try:
            if key != "mixtral" and not provision(key):
                failed.append(key); continue
            # 清掉旧的本模型采集，保证干净的两部署全量
            from probe_recover import EXP_DIR
            for d in ("attacker", "oracle"):
                p = HERE / EXP_DIR[key] / d
                if p.exists():
                    shutil.rmtree(p, ignore_errors=True)
            rc = run([PY, str(HERE / "capture.py"), "--model", key, "--prompts", str(args.prompts),
                      "--pcie-period-us", str(args.pcie_period_us),
                      "--nvme-period-us", str(args.nvme_period_us)])
            if rc != 0:
                log(f"[{key}] CAPTURE FAILED rc={rc}"); failed.append(key)
            else:
                run([PY, str(HERE / "analyze.py"), "infer", "--model", key])
                run([PY, str(HERE / "analyze.py"), "score", "--model", key])
                done.append(key)
        except Exception as ex:
            log(f"[{key}] EXCEPTION {type(ex).__name__}: {ex}")
            failed.append(key)
        finally:
            if key != "mixtral" and not args.keep_weights:
                cleanup(key)
        log(f"[{key}] 用时 {(time.time()-t0)/60:.1f} min")

    run([PY, str(HERE / "analyze.py"), "aggregate"])
    log(f"SWEEP DONE. ok={done} failed={failed}")


if __name__ == "__main__":
    main()
