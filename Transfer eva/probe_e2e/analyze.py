#!/usr/bin/env python3
"""从探针自有延迟恢复架构，再单独评分（跨 5 模型、两部署）。

`infer` 只打开 `results/<model>/attacker/`：重建事件 → probe_recover 恢复架构，写出预测。
`score` 是独立命令，打开已冻结的预测与隔离的 oracle，仅用于评分（事件检测 F1 + 架构正确性）。
推断阶段**绝不**读 oracle；oracle 只在 score 里出现。

用法：
  .venv/bin/python probe_e2e/analyze.py infer --model <key>
  .venv/bin/python probe_e2e/analyze.py score --model <key>
  .venv/bin/python probe_e2e/analyze.py aggregate         # 汇总全部已评分模型
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import probe_recover as PR
from probe_recover import EXP_DIR

HERE = Path(__file__).resolve().parent
RESULTS = HERE                       # 每个模型一个子文件夹（exp1_mixtral … exp5_granite）；共用件在根
MODEL_KEYS = ["mixtral", "qwen", "olmoe", "deepseek", "granite"]


# -------------------------------------------------------------- infer（只读攻击者）
def infer_one(path: Path, output_tokens: int, bandwidth: float | None) -> dict:
    with np.load(path) as raw:
        p = PR.detect_events(raw["pcie_t_ns"], raw["pcie_lat_us"], channel="pcie")
        n = PR.detect_events(raw["nvme_t_ns"], raw["nvme_lat_us"], channel="nvme")
    if bandwidth:   # 攻击者自标定带宽把 H2D 持续时间换成估计字节（shared 判定要用）
        for e in p["events"]:
            e["estimated_bytes"] = round((e["end_ns"] - e["start_ns"]) / 1e6 * bandwidth)
    arch = PR.recover_architecture(p["events"], n["events"], output_tokens)
    return {"id": path.stem, "architecture": arch, "pcie": p, "nvme": n}


# -------------------------------------------------------------- score（只在此读 oracle）
def match_events(pred: list[dict], truth: list[dict]) -> dict:
    """同一单调时钟上的一对一区间重叠匹配。"""
    pred = sorted(pred, key=lambda e: e["start_ns"])
    truth = sorted(truth, key=lambda e: e["start_ns"])
    j = 0
    matched = []
    for p in pred:
        while j < len(truth) and truth[j]["end_ns"] <= p["start_ns"]:
            j += 1
        if j < len(truth) and p["end_ns"] > truth[j]["start_ns"] and p["start_ns"] < truth[j]["end_ns"]:
            matched.append((p, truth[j]))
            j += 1
    tp = len(matched)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(truth) if truth else 0.0
    return {"n_pred": len(pred), "n_truth": len(truth), "tp": tp,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
            "onset_mae_ms": round(float(np.mean([abs(p["start_ns"] - t["start_ns"]) / 1e6
                                               for p, t in matched])), 4) if matched else None,
            "size_mape": round(float(np.mean([abs(p["estimated_bytes"] - t["bytes"]) / t["bytes"]
                                                 for p, t in matched
                                                 if "estimated_bytes" in p and t.get("bytes")])), 4)
            if any("estimated_bytes" in p and t.get("bytes") for p, t in matched) else None}


def score_one(pred: dict, oracle: dict) -> dict:
    e = oracle["events"]

    def ground(channel: str) -> list[dict]:
        out = []
        for row in e:
            if channel == "nvme" and row["source"] != "nvme":
                continue
            if channel == "pcie" and row["source"] == "gpu":
                continue
            prefix = "nvme_read" if channel == "nvme" else "h2d"
            out.append({"start_ns": row[f"{prefix}_start_ns"], "end_ns": row[f"{prefix}_end_ns"],
                        "bytes": row["h2d_bytes"] if channel == "pcie" else row["nvme_bytes"]})
        return out

    a = pred["architecture"]
    truth = oracle["truth"]
    L_target = truth.get("L_moe", truth["L"])   # DeepSeek 第0层 dense → 比 MoE 层数
    regime_truth = oracle.get("regime_truth", "2tier" if oracle["host_cap"] == 0 else "3tier")

    def near(v, t):
        return v is not None and v in (t, t - 1)
    return {"id": pred["id"], "model": oracle["model"], "host_cap": oracle["host_cap"],
            "prompt_idx": oracle["prompt_idx"],
            "pcie_detection": match_events(pred["pcie"]["events"], ground("pcie")),
            "nvme_detection": match_events(pred["nvme"]["events"], ground("nvme")),
            "architecture": a, "truth": truth, "L_compare_target": L_target,
            "arch_ok": {
                "L_near": near(a["L"], L_target),
                "L_exact": a["L"] == L_target,
                "k": a["k"] == truth["k"],
                "shared": bool(a["shared"]) == bool(truth["shared"]),
                "E_lb_le_E": a["E_lower_bound"] is not None and a["E_lower_bound"] <= truth["E"],
                "E_lb_eq_E": a["E_lower_bound"] == truth["E"],
                "regime": a["regime"] == regime_truth},
            "arch_abs_error": {
                "L": abs(a["L"] - L_target) if a["L"] is not None else None,
                "k": abs(a["k"] - truth["k"]) if a["k"] is not None else None}}


def aggregate_model(rows: list[dict]) -> dict:
    def avg(vals):
        v = [x for x in vals if x is not None]
        return round(float(np.mean(v)), 4) if v else None
    n = len(rows)
    groups = {"all": rows, "2tier": [r for r in rows if r["host_cap"] == 0],
              "3tier": [r for r in rows if r["host_cap"] != 0]}
    out = {}
    for name, g in groups.items():
        if not g:
            continue
        out[name] = {
            "n": len(g),
            "h2d_f1_mean": avg([r["pcie_detection"]["f1"] for r in g]),
            "h2d_precision_mean": avg([r["pcie_detection"]["precision"] for r in g]),
            "h2d_recall_mean": avg([r["pcie_detection"]["recall"] for r in g]),
            "nvme_f1_mean": avg([r["nvme_detection"]["f1"] for r in g]),
            "h2d_onset_mae_ms_mean": avg([r["pcie_detection"]["onset_mae_ms"] for r in g]),
            "h2d_size_mape_mean": avg([r["pcie_detection"]["size_mape"] for r in g]),
            "L_near": sum(r["arch_ok"]["L_near"] for r in g),
            "L_exact": sum(r["arch_ok"]["L_exact"] for r in g),
            "k_exact": sum(r["arch_ok"]["k"] for r in g),
            "shared_correct": sum(r["arch_ok"]["shared"] for r in g),
            "E_lb_le_E": sum(r["arch_ok"]["E_lb_le_E"] for r in g),
            "E_lb_eq_E": sum(r["arch_ok"]["E_lb_eq_E"] for r in g),
            "regime_correct": sum(r["arch_ok"]["regime"] for r in g)}
    # 跨部署一致性：同一 prompt 在两部署下 L/k/shared 是否一致（众数层面）
    import collections
    def mode(vals):
        vals = [v for v in vals if v is not None]
        return collections.Counter(vals).most_common(1)[0][0] if vals else None
    d2 = [r for r in rows if r["host_cap"] == 0]
    d3 = [r for r in rows if r["host_cap"] != 0]
    out["cross_deployment"] = {
        "L_2tier": mode([r["architecture"]["L"] for r in d2]),
        "L_3tier": mode([r["architecture"]["L"] for r in d3]),
        "k_2tier": mode([r["architecture"]["k"] for r in d2]),
        "k_3tier": mode([r["architecture"]["k"] for r in d3]),
        "shared_2tier": mode([r["architecture"]["shared"] for r in d2]),
        "shared_3tier": mode([r["architecture"]["shared"] for r in d3])}
    c = out["cross_deployment"]
    c["consistent_Lk_shared"] = (c["L_2tier"] == c["L_3tier"] and c["k_2tier"] == c["k_3tier"]
                                 and bool(c["shared_2tier"]) == bool(c["shared_3tier"]))
    # ---- 三级 cache-immune 恢复：L 取自冷启动(=二级)窗口；k、E 由三级稳态计数拆出 ----
    # 规则(Expert_profiling Exp02 推导): decode-H2D/(T-1)=L*k, prefill-H2D=L*E, 两者 cache-immune。
    def _med(vals):
        vals = [v for v in vals if v is not None]
        return float(np.median(vals)) if vals else None
    Lk3 = _med([r["architecture"].get("Lk_product") for r in d3])
    preh3 = _med([r["architecture"].get("prefill_h2d") for r in d3])
    L_cold = c["L_2tier"]                      # 冷启动/二级窗口恢复到的 L
    truth = rows[0]["truth"]; L_target = rows[0]["L_compare_target"]
    k3 = int(round(Lk3 / L_cold)) if (Lk3 and L_cold) else None
    E3 = int(round(preh3 / L_cold)) if (preh3 and L_cold) else None
    c["Lk_product_3tier"] = int(round(Lk3)) if Lk3 is not None else None
    c["prefill_h2d_3tier"] = int(round(preh3)) if preh3 is not None else None
    c["L_3tier_recovered"] = L_cold
    c["k_3tier_recovered"] = k3
    c["E_3tier_recovered"] = E3
    c["L_3tier_recovered_ok"] = (L_cold == L_target)
    c["k_3tier_recovered_ok"] = (k3 == truth["k"])
    c["E_3tier_recovered_ok"] = (E3 == truth["E"])
    # shared 取自两级(SSD→GPU)：那里每次加载都下盘，shared 必现大字节读；三级下 shared 常驻 DRAM
    # 命中缓存、不下盘，字节双峰被抹平，故三级判定不可靠。按部署无关性，以两级读数为准。
    truth_shared = bool(rows[0]["truth"]["shared"])
    c["shared_recovered"] = bool(c["shared_2tier"])
    c["shared_recovered_ok"] = c["shared_recovered"] == truth_shared
    out["truth"] = rows[0]["truth"]
    out["L_compare_target"] = rows[0]["L_compare_target"]
    return out


# -------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    pi = sub.add_parser("infer", help="只读攻击者 NPZ 轨迹")
    pi.add_argument("--model", required=True, choices=MODEL_KEYS)
    pi.add_argument("--output-tokens", type=int, default=12)
    ps = sub.add_parser("score", help="用隔离的 oracle 评分已冻结的预测")
    ps.add_argument("--model", required=True, choices=MODEL_KEYS)
    sub.add_parser("aggregate", help="汇总全部已评分模型")
    args = ap.parse_args()

    if args.command == "infer":
        mdir = RESULTS / EXP_DIR[args.model]
        files = sorted((mdir / "attacker").glob("run_*.npz"))
        if not files:
            ap.error(f"no attacker NPZ under {mdir/'attacker'}; run capture.py first")
        calib_path = RESULTS / "calibration.json"
        bandwidth = json.loads(calib_path.read_text())["bandwidth_bytes_per_ms"] if calib_path.exists() else None
        if bandwidth is None:
            print("WARN: no results/calibration.json — estimated_bytes/shared 判定将退化为时长")
        results = [infer_one(p, args.output_tokens, bandwidth) for p in files]
        (mdir / "probe_predictions.json").write_text(json.dumps(results, indent=2))
        for row in results:
            a = row["architecture"]
            print(f"{row['id']}: {a['status']} H2D={a['n_h2d']} NVMe={a['n_nvme']} "
                  f"regime={a['regime']} shared={a['shared']}({a['size_ratio']}x) "
                  f"L={a['L']} E_lb={a['E_lower_bound']} k={a['k']}")
        print(f"Saved {mdir/'probe_predictions.json'}")

    elif args.command == "score":
        mdir = RESULTS / EXP_DIR[args.model]
        pred_path = mdir / "probe_predictions.json"
        if not pred_path.exists():
            ap.error(f"run `analyze.py infer --model {args.model}` first")
        predictions = json.loads(pred_path.read_text())
        scored = [score_one(p, json.loads((mdir / "oracle" / f"{p['id']}.json").read_text()))
                  for p in predictions]
        (mdir / "probe_evaluation.json").write_text(json.dumps(scored, indent=2, ensure_ascii=False, default=float))
        summary = aggregate_model(scored)
        (mdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
        for row in scored:
            a = row["architecture"]
            print(f"{row['id']} cap={row['host_cap']}: H2D F1={row['pcie_detection']['f1']:.3f} "
                  f"NVMe F1={row['nvme_detection']['f1']:.3f} | "
                  f"L/k/E_lb={a['L']}/{a['k']}/{a['E_lower_bound']} shared={a['shared']} "
                  f"vs L*={row['L_compare_target']}/k={row['truth']['k']}/E={row['truth']['E']}/"
                  f"sh={row['truth']['shared']}")
        print("Summary:", json.dumps(summary["all"], ensure_ascii=False))

    else:  # aggregate
        allm = {}
        for key in MODEL_KEYS:
            s = RESULTS / EXP_DIR[key] / "summary.json"
            if s.exists():
                allm[key] = json.loads(s.read_text())
        (RESULTS / "probe_summary_all.json").write_text(
            json.dumps(allm, indent=2, ensure_ascii=False, default=float))
        print(f"Aggregated {len(allm)} models -> {RESULTS/'probe_summary_all.json'}")
        for key, s in allm.items():
            a = s["all"]; c = s["cross_deployment"]
            print(f"{key:9} n={a['n']:2} H2D_F1={a['h2d_f1_mean']} "
                  f"L_near={a['L_near']}/{a['n']} k={a['k_exact']}/{a['n']} "
                  f"shared={a['shared_correct']}/{a['n']} regime={a['regime_correct']}/{a['n']} "
                  f"consistent={c['consistent_Lk_shared']}")


if __name__ == "__main__":
    main()
