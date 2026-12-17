#!/usr/bin/env python3
"""exp1–5 · 单模型在**两种部署**下的架构恢复验证（跑一个模型、存结果、再删权重）。

对指定模型各跑一遍：
  ① 两级 SSD→GPU   (host_capacity_per_layer=0)  → classify_regime 应判 2tier
  ② 三级 SSD→DRAM→GPU (host_capacity_per_layer=HC) → 应判 3tier
两种部署都用**同一套通用规律恢复**（verify_crossmodel_2tier.estimate_twotier）：
  classify → 按 H2D 时长切 big/small 判 shared → 规律① 数 L、自相关首正峰定 k、E 给覆盖下界。
关键：L/k/有无shared **跨两种部署一致**（计数与周期对缓存免疫），只有 regime 判定不同。

用法：.venv/bin/python common/run_model_both.py <mixtral|qwen|olmoe|granite|deepseek>
输出：<对应 exp 文件夹>/results/both_deployments.json
需 GPU + 该模型的 model_src/expert_store 已就位。
"""
from __future__ import annotations
import gc, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent   # common/
TEVA = HERE.parent                        # Transfer eva/
CROSS = TEVA / "crossmodel"               # exp1–5 跨模型泛化套件
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TEVA / "common"))
from verify_crossmodel_2tier import (estimate_twotier, PROMPTS, OUTPUT_TOKENS,
                                     load_mixtral, load_qwen, load_olmoe, load_granite, near)


def load_deepseek():
    d = CROSS / "exp4_deepseek"
    sys.path.insert(0, str(d / "src"))
    from deepseek_runtime import DeepseekOffloadRuntime
    cfg = json.load(open(d / "model_src/config.json"))
    rt = DeepseekOffloadRuntime(d / "model_src", d / "expert_store_deepseek", gpu_capacity_per_layer=1)
    # 第 0 层为 dense（无 MoE 模块），故可恢复的 MoE 层数 = L-1；shared expert 每 token 加载
    truth = {"L": cfg["num_hidden_layers"], "L_moe": cfg["num_hidden_layers"] - 1,
             "E": cfg["n_routed_experts"], "k": cfg["num_experts_per_tok"], "shared": True}
    return rt, truth


# 模型键 -> (loader, crossmodel/exp 目录, 三级 host cap/层)。HC 取 ~E/2：足以产生 DRAM 命中(判 3tier)、又受控内存。
MODELS = {
    "mixtral":  (load_mixtral,  "crossmodel/exp1_mixtral",   4),
    "qwen":     (load_qwen,     "crossmodel/exp2_qwen",     24),
    "olmoe":    (load_olmoe,    "crossmodel/exp3_olmoe",    32),
    "granite":  (load_granite,  "crossmodel/exp5_granite",  20),
    "deepseek": (load_deepseek, "crossmodel/exp4_deepseek", 16),
}


def run_deployment(rt, host_cap):
    rt.host_capacity_per_layer = host_cap
    ests = []
    for pr in PROMPTS:
        ids = rt.tokenizer(pr, return_tensors="pt").input_ids
        rt.reset(gpu=True, host=True)
        out = rt.run_ids(ids, output_tokens=OUTPUT_TOKENS, record_oracle=True)
        ests.append(estimate_twotier(out))

    def mode(key):
        vals = [e[key] for e in ests if e.get(key) is not None]
        return Counter(vals).most_common(1)[0][0] if vals else None
    return {"host_cap": host_cap, "regime": mode("regime"), "L": mode("L"), "k": mode("k"),
            "shared": mode("shared"), "E_lb": mode("E_lb"), "size_ratio": mode("size_ratio"),
            "per_prompt": ests}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MODELS:
        print("用法: run_model_both.py <mixtral|qwen|olmoe|granite|deepseek>"); sys.exit(1)
    key = sys.argv[1]
    loader, expdir, hc = MODELS[key]
    rt, truth = loader()
    L_target = truth.get("L_moe", truth["L"])   # DeepSeek 第0层 dense，比对用 MoE 层数

    deployments = {}
    for label, cap in [("2tier_ssd_gpu", 0), ("3tier_ssd_dram_gpu", hc)]:
        r = run_deployment(rt, cap)
        exp2tier = (label == "2tier_ssd_gpu")
        r["regime_ok"] = (r["regime"] == ("2tier" if exp2tier else "3tier"))
        r["L_ok"] = near(r["L"], L_target)
        r["k_ok"] = r["k"] == truth["k"]
        r["shared_ok"] = bool(r["shared"]) == truth["shared"]
        deployments[label] = r
        print(f"[{key}] {label:>20} host_cap={cap:<3} regime={r['regime']}({'OK' if r['regime_ok'] else 'X'}) "
              f"L={r['L']}/{L_target}({'OK' if r['L_ok'] else 'X'}) "
              f"k={r['k']}/{truth['k']}({'OK' if r['k_ok'] else 'X'}) "
              f"shared={r['shared']}/{truth['shared']}({'OK' if r['shared_ok'] else 'X'}) "
              f"E_lb={r['E_lb']}/{truth['E']}")

    # 跨部署一致性：L/k/shared 应与部署无关（计数+周期对缓存免疫）
    d2, d3 = deployments["2tier_ssd_gpu"], deployments["3tier_ssd_dram_gpu"]
    consistent = (d2["L"] == d3["L"] and d2["k"] == d3["k"] and bool(d2["shared"]) == bool(d3["shared"]))
    out = {"model": key, "truth": truth, "L_compare_target": L_target,
           "deployments": deployments,
           "cross_deployment_consistent_Lk_shared": consistent,
           "regime_split_ok": d2["regime"] == "2tier" and d3["regime"] == "3tier"}
    print(f"[{key}] 跨部署 L/k/shared 一致: {consistent} | regime 两分(2tier/3tier)正确: {out['regime_split_ok']}")

    resdir = TEVA / expdir / "results"
    resdir.mkdir(parents=True, exist_ok=True)
    (resdir / "both_deployments.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print(f"Saved -> {resdir/'both_deployments.json'}")
    del rt; gc.collect()
    import torch; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
