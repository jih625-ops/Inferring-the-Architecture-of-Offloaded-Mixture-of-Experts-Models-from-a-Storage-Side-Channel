#!/usr/bin/env python3
"""common · 跨模型两部署架构恢复的**共用件**（统一恢复器 + 各模型 runtime 加载器）。

核心对外接口（被 `common/run_model_both.py` import）：
  estimate_twotier(out) —— 从一次推理的事件流恢复 L / E下界 / k / 有无 shared / 字节比；
  load_mixtral/load_qwen/load_olmoe/load_granite —— 懒加载各模型的 offload runtime 与真值；
  PROMPTS / OUTPUT_TOKENS / near —— 基准混合提示词、生成步数、容 off-by-1 的比对。

恢复法：按 H2D **传输字节数**双峰切 big/small；若 big 明显更大(≥1.5×)且占比小 → 有 shared，
  big/步=L、small/步=L×k；否则无 shared、全为 routed、L=round(每步数/k)。k=routed-only 间隔
  自相关首个正局部峰（间隔减去各事件自身 NVMe 读时长，周期对缓存免疫）。

本模块主要作为库被引入；其 `main()` 是一个**遗留**的两级(host=0)单跑入口（Mixtral/Qwen/OLMoE/
Granite），已被 `run_model_both.py` 的两部署流程取代，输出写到 `common/legacy_results/`，非权威结果。
权威的两部署结果见各 `expN_*/results/both_deployments.json`。
"""
from __future__ import annotations
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent   # common/
TEVA = HERE.parent                        # Transfer eva/
CROSS = TEVA / "crossmodel"               # exp1–5 跨模型泛化套件
PROJECT = TEVA.parent / "Expert_profiling"
sys.path.insert(0, str(TEVA / "common"))
import moe_cache_sim as S
import arch_rules as AR

OUTPUT_TOKENS = 12
import sys as _sys, pathlib as _pl  # PROMPTS 来自基准混合数据集
for _p in _pl.Path(__file__).resolve().parents:
    for _c in (_p / "Expert_profiling" / "src", _p / "src"):
        if (_c / "prompt_dataset.py").exists():
            _sys.path.insert(0, str(_c)); break
    else:
        continue
    break
from prompt_dataset import PROMPTS  # MMLU + HumanEval + GSM8K + Alpaca(对话)


def _dur(e):
    return e["h2d_end_ns"] - e["h2d_start_ns"]


def _gap_ns(a, b):
    """b 紧随 a：两次 H2D 之间的空档，减去 b 自身的 NVMe 读时长（命中/无读则 0）。
    得到不含下盘抖动的纯计算间隔，使规律②的周期对缓存状态免疫。"""
    gap = b["h2d_start_ns"] - a["h2d_end_ns"]
    rs, re = b.get("nvme_read_start_ns"), b.get("nvme_read_end_ns")
    if b.get("source") == "nvme" and rs is not None and re is not None:
        gap -= max(re - rs, 0)
    return float(gap)


def _autocorr_period(seqs):
    def ac(lag):
        vals = []
        for g in seqs:
            if len(g) > lag and g.std() > 0:
                z = (g - g.mean()) / g.std()
                vals.append(float(np.mean(z[:-lag] * z[lag:])))
        return float(np.mean(vals)) if vals else 0.0
    if not seqs:
        return None
    a = {lag: ac(lag) for lag in range(1, 12)}
    for lag in range(2, 11):
        if a[lag] > 0.03 and a[lag] > a[lag - 1] and a[lag] >= a[lag + 1]:
            return lag
    return 1 if a[1] > 0.03 else None


def estimate_twotier(out):
    """两级(host=0)下的通用规律①恢复：返回 regime / L / k / shared? / E 下界。"""
    ev = out["events"]; se = out["step_end_ns"]
    nongpu = [e for e in ev if e.get("source") != "gpu"]
    dec = [e for e in nongpu if e.get("phase") == "decode"]
    pre = [e for e in nongpu if e.get("phase") == "prefill"]
    regime = S.classify_regime(ev)["regime"]
    if len(dec) < 20:
        return {"regime": regime, "L": None, "k": None, "shared": None, "E_lb": None, "size_ratio": None}

    # 按**传输字节数**(h2d_bytes，即 PCIe 搬运的精确大小)切 big/small，而非 H2D 时长。
    # 字节数是无噪声的旁路量：shared expert 文件恰为 routed 的整数倍(DeepSeek 2×、Qwen 4×)，
    # 故 2× 这种临界情形也能稳健判出；时长受抖动影响在 2× 处分辨不开。旧事件无 h2d_bytes 时退回时长。
    sizes = np.array([float(e.get("h2d_bytes") or _dur(e)) for e in dec], float)
    thr = float(np.exp(AR.otsu(np.log(sizes)))) if sizes.std() > 0 else float(sizes.max()) + 1.0
    big = [e for e in dec if float(e.get("h2d_bytes") or _dur(e)) > thr]
    small = [e for e in dec if float(e.get("h2d_bytes") or _dur(e)) <= thr]
    big_s = sizes[sizes > thr]; small_s = sizes[sizes <= thr]
    ratio = (float(np.median(big_s)) / float(np.median(small_s))) \
        if (len(big_s) and len(small_s) and np.median(small_s)) else 1.0
    frac_big = len(big) / len(dec)
    shared = bool(ratio > 1.5 and frac_big < 0.5)    # 一个明显更大(≥1.5×)、占比小的尺寸簇 → shared expert

    # 决定 routed 事件集合（有 shared 则去掉 big；按字节阈值，与上面一致）
    def is_routed(e):
        return (float(e.get("h2d_bytes") or _dur(e)) <= thr) if shared else True

    big_per_step, routed_per_step, routed_seqs = [], [], []
    for i in range(1, len(se)):
        step = sorted([e for e in dec if se[i - 1] <= e["h2d_start_ns"] < se[i]],
                      key=lambda e: e["h2d_start_ns"])
        if not step:
            continue
        routed = [e for e in step if is_routed(e)]
        big_per_step.append(len(step) - len(routed))
        routed_per_step.append(len(routed))
        if len(routed) >= 8:
            # 间隔 = 相邻 H2D 之间的空档，并**减去后一事件自己的 NVMe 读时长**（命中则为 0）。
            # 三级里缓存未命中会在空档内插入一次下盘读，污染间隔、给高 k 注入次谐波(如 OLMoE k=8→假 4)；
            # 观测者同时看得到 NVMe 流，减掉它 → 得到纯计算间隔，周期对缓存状态真正免疫。
            routed_seqs.append(np.array([_gap_ns(routed[j - 1], routed[j])
                                         for j in range(1, len(routed))], float))
    k = _autocorr_period(routed_seqs)
    routed_med = float(np.median(routed_per_step)) if routed_per_step else None
    if shared:
        L = int(round(np.median(big_per_step))) if big_per_step else None     # shared/步 = L
    else:
        L = int(round(routed_med / k)) if (routed_med and k) else None        # 无 shared：count/k
    pre_routed = sum(1 for e in pre if is_routed(e))
    E_lb = int(round(pre_routed / L)) if L else None
    return {"regime": regime, "L": L, "k": k, "shared": bool(shared),
            "E_lb": E_lb, "size_ratio": round(ratio, 2)}


# ---- 各模型 runtime 懒加载 ----
def load_mixtral():
    sys.path.insert(0, str(PROJECT / "src"))
    from mixtral_runtime import MixtralOffloadRuntime
    cfg = json.load(open(PROJECT / "artifacts/source_metadata/config.json"))
    rt = MixtralOffloadRuntime(PROJECT, gpu_capacity_per_layer=1)
    truth = {"L": cfg["num_hidden_layers"], "E": cfg["num_local_experts"],
             "k": cfg["num_experts_per_tok"], "shared": False}
    return rt, truth


def load_qwen():
    q = CROSS / "exp2_qwen"
    sys.path.insert(0, str(q / "src"))
    from qwen_runtime import QwenOffloadRuntime
    cfg = json.load(open(q / "model_src/config.json"))
    rt = QwenOffloadRuntime(q / "model_src", q / "expert_store_qwen", gpu_capacity_per_layer=1)
    truth = {"L": cfg["num_hidden_layers"], "E": cfg["num_experts"],
             "k": cfg["num_experts_per_tok"], "shared": True}
    return rt, truth


def load_olmoe():
    o = CROSS / "exp3_olmoe"
    sys.path.insert(0, str(o / "src"))
    from olmoe_runtime import OlmoeOffloadRuntime
    cfg = json.load(open(o / "model_src/config.json"))
    rt = OlmoeOffloadRuntime(o / "model_src", o / "expert_store_olmoe", gpu_capacity_per_layer=1)
    truth = {"L": cfg["num_hidden_layers"], "E": cfg["num_experts"],
             "k": cfg["num_experts_per_tok"], "shared": False}
    return rt, truth


def load_granite():
    g = CROSS / "exp5_granite"
    sys.path.insert(0, str(g / "src"))
    from granite_runtime import GraniteOffloadRuntime
    cfg = json.load(open(g / "model_src/config.json"))
    rt = GraniteOffloadRuntime(g / "model_src", g / "expert_store_granite", gpu_capacity_per_layer=1)
    truth = {"L": cfg["num_hidden_layers"], "E": cfg["num_local_experts"],
             "k": cfg["num_experts_per_tok"], "shared": False}
    return rt, truth


MODELS = [("Mixtral-8x7B", load_mixtral), ("Qwen1.5-MoE-A2.7B", load_qwen),
          ("OLMoE-1B-7B", load_olmoe), ("Granite-3.0-3b-a800m", load_granite)]


def near(v, t):
    return v is not None and v in (t, t - 1)


def main():
    out = {"deployment": "2-tier SSD->GPU (host=0)", "rule": "classify_regime -> 规律①",
           "note": "DeepSeek 权重已删，不在此重跑；三级见 verify_real/verify_qwen", "by_model": {}}
    print(f"{'model':>22} | {'判定':>6} | {'L(真)':>8} | {'k(真)':>7} | {'shared(真)':>11} | {'E下界/真':>9}")
    for name, loader in MODELS:
        try:
            rt, truth = loader()
        except Exception as ex:
            print(f"{name:>22} | 跳过（加载失败：{type(ex).__name__}: {str(ex)[:40]}）")
            out["by_model"][name] = {"skipped": str(ex)[:120]}
            continue
        ests = []
        for pr in PROMPTS:
            ids = rt.tokenizer(pr, return_tensors="pt").input_ids
            if hasattr(rt, "reset"):
                rt.reset(gpu=True, host=True)
            ests.append(estimate_twotier(rt.run_ids(ids, output_tokens=OUTPUT_TOKENS, record_oracle=True)))

        def mode(key):
            vals = [e[key] for e in ests if e.get(key) is not None]
            return Counter(vals).most_common(1)[0][0] if vals else None
        res = {"truth": truth, "regime": mode("regime"), "L": mode("L"), "k": mode("k"),
               "shared": mode("shared"), "E_lb": mode("E_lb"), "size_ratio": mode("size_ratio"),
               "L_ok": near(mode("L"), truth["L"]), "k_ok": mode("k") == truth["k"],
               "shared_ok": bool(mode("shared")) == truth["shared"]}
        out["by_model"][name] = res
        print(f"{name:>22} | {str(res['regime']):>6} | {str(res['L'])+'/'+str(truth['L']):>8} | "
              f"{str(res['k'])+'/'+str(truth['k']):>7} | {str(res['shared'])+'/'+str(truth['shared']):>11} | "
              f"{str(res['E_lb'])+'/'+str(truth['E']):>9}")
        del rt
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()

    done = [m for m, r in out["by_model"].items() if "skipped" not in r]
    cls_ok = all(out["by_model"][m]["regime"] == "2tier" for m in done)
    Lk_ok = all(out["by_model"][m]["L_ok"] and out["by_model"][m]["k_ok"] for m in done)
    sh_ok = all(out["by_model"][m]["shared_ok"] for m in done)
    out["classify_all_2tier"] = cls_ok; out["Lk_all_ok"] = Lk_ok; out["shared_all_ok"] = sh_ok
    print(f"\n两级全判 2tier：{cls_ok}")
    print(f"L(容off-by-1) 与 k 全对：{Lk_ok}")
    print(f"有无 shared 全判对：{sh_ok}")
    print("（E catalog 下界：大 E 模型短 prompt 覆盖不全，诚实标注）")
    (HERE / "legacy_results").mkdir(parents=True, exist_ok=True)
    (HERE / "legacy_results" / "crossmodel_2tier.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print(f"Saved -> {HERE/'legacy_results'/'crossmodel_2tier.json'}")


if __name__ == "__main__":
    main()
