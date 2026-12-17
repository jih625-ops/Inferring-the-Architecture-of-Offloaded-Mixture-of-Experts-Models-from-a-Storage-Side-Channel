#!/usr/bin/env python3
"""白盒：缓存部署下各信道的加载签名（第一步·缓存域规律）。

第一步的另一支白盒刻画——不再强制冷加载，而是在带 DRAM 缓存的正常三级部署下，
看每次 expert 访问走哪条路、各信道如何响应。三路签名（由 runtime get() 决定）：

  访问情形            NVMe 读   H2D 拷贝   说明
  GPU 常驻            ✗         ✗         命中 gpu_entries，两条信道都静默
  host DRAM 命中      ✗         ✓         _host_data 命中 host_entries，仍需 H2D 搬上 GPU
  cold miss           ✓         ✓         O_DIRECT 落盘读 + H2D

由此得三条缓存域规律：
  (1) H2D 计数 = host + nvme = 所有非 GPU 常驻的 load → 对 DRAM 缓存**免疫**（恒定）。
  (2) NVMe 计数 = 只数 cold miss → 缓存越热漏得越多（单调下降）。
  (3) NVMe/H2D 之差 = host DRAM 命中数；GPU 常驻在两条信道都静默（恢复时的盲点）。

数据来源：`data/mixtral_cache_source_counts.json` —— 由本实验的 `collect_cache_regime.py` 在**已知模型
Mixtral-8x7B**（第一步 runtime/artifacts）上采集：固定 gpu_capacity=2、host_capacity ∈ {0,2,4,6}、同一组
prompt 真实推理，记逐 host_cap 的访问-来源计数。只做分析可直接用仓库自带的这份 JSON（无需 GPU）。

用法：  .venv/bin/python src/cache_regime_profile.py
输出：  results/cache_regime_signature.json + figures/cache_regime.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # experiments/02_cache_regime_profiling
DATA = EXP / "data" / "mixtral_cache_source_counts.json"
(EXP / "results").mkdir(exist_ok=True)
(EXP / "figures").mkdir(exist_ok=True)

# 三路信道签名（由 runtime get() 决定，供人读 / 写进 json）
SIGNATURE = {
    "gpu_resident": {"nvme_read": False, "h2d_copy": False,
                     "note": "命中 gpu_entries，两条信道都静默（恢复盲点）"},
    "host_dram_hit": {"nvme_read": False, "h2d_copy": True,
                      "note": "host_entries 命中，无落盘读但仍 H2D 搬上 GPU"},
    "cold_miss": {"nvme_read": True, "h2d_copy": True,
                  "note": "O_DIRECT 落盘读 + H2D（第一步冷加载即恒在此情形）"},
}


def main():
    raw = json.loads(DATA.read_text())
    gpu_cap = raw["gpu_cap"]
    by = raw["by_host_cap"]
    host_caps = sorted(by, key=int)

    rows, h2d_set, nvme_set, gpu_set, host_set = [], [], [], [], []
    for hc in host_caps:
        d = by[hc]
        gpu, host, nvme = d["gpu"], d["host"], d["nvme"]
        h2d = host + nvme                 # 非 GPU 常驻的 load 都做 H2D
        rows.append({
            "host_cap": int(hc),
            "gpu_resident": gpu, "host_dram_hit": host, "cold_miss_nvme": nvme,
            "h2d_count": h2d, "total_accesses": d["accesses"],
            "dram_hit_eq_nvme_h2d_gap": host,          # = H2D − NVMe
        })
        gpu_set.append(gpu); host_set.append(host); nvme_set.append(nvme); h2d_set.append(h2d)

    base_nvme = nvme_set[0]
    h2d_const = len(set(h2d_set)) == 1

    # ---- 两种部署拓扑的「完整流信道」（白盒规律，纯计数派生；第二步两部署验证 据此做恢复）----
    # 完整计算流 = 所有非 GPU 常驻的 expert load = host + nvme = H2D 计数。
    # 两级(host=0,无 DRAM)：无 host 命中 → NVMe == H2D，SSD 读流本身就是完整流(1:1)。
    # 三级(host≥1,有 DRAM)：host 命中不下盘 → NVMe < H2D(漏)，只有 H2D 仍是完整流(缓存免疫)。
    deployment = {
        "complete_stream_definition": "非 GPU 常驻的 load 总数 = host + nvme = H2D 计数",
        "two_tier_ssd_gpu": {
            "host_cap": 0,
            "nvme": nvme_set[0], "h2d": h2d_set[0], "host_hit": host_set[0],
            "ssd_is_complete_stream": nvme_set[0] == h2d_set[0] and host_set[0] == 0,
            "claim": "两级 SSD→GPU：无 DRAM 中间层 → SSD 读流 == 完整计算流(1:1) → 直接数 NVMe 即可",
        },
        "three_tier_ssd_dram_gpu": {
            "host_caps": [int(h) for h in host_caps[1:]],
            "nvme": nvme_set[1:], "h2d": h2d_set[1:],
            "ssd_incomplete": all(n < h2d_set[0] for n in nvme_set[1:]),
            "h2d_is_complete_immune": h2d_const,
            "claim": "三级 SSD→DRAM→GPU：缓存命中不下盘 → SSD 漏、只有 H2D 是完整且缓存免疫的流 → 数 H2D",
        },
    }

    # ---- 逐层结构的更深规律（从 perlayer_nvme 纯计数挖；不依赖身份/arch_rules）----
    PL = {int(h): np.array(by[h]["perlayer_nvme"], float) for h in host_caps}
    v0 = PL[0]
    Ln = len(v0)
    quantum = float(np.median(v0))
    retention = {}
    for h in [int(c) for c in host_caps if int(c) > 0]:
        frac = PL[h] / PL[0]
        retention[h] = {"keep_mean_pct": round(float(frac.mean()) * 100, 1),
                        "keep_std_pp": round(float(frac.std()) * 100, 1),
                        "corr_with_host0": round(float(np.corrcoef(PL[0], PL[h])[0, 1]), 2)}
    perlayer = {
        "layer_quantum": {
            "mean": round(float(v0.mean()), 1), "cv_pct": round(float(v0.std() / v0.mean() * 100), 1),
            "layer_position_corr": round(float(np.corrcoef(np.arange(Ln), v0)[0, 1]), 2),
            "claim": "冷态每层 load 计数是稳定量子（低 CV、无层位偏置）→ 时间线 = 一串等量块",
        },
        "cache_reduction_uniform": {
            "per_host": retention,
            "claim": "DRAM 缓存逐层按近似同一比例削减（热专家驱动、层无关）→ 逐层 shape 保留、仅整体缩放",
        },
        "count_identity_L": {
            "cold_prefill_total": int(v0.sum()), "layer_quantum_median": quantum,
            "L_from_identity": round(float(v0.sum()) / quantum), "true_L": Ln,
            "claim": "L = 冷prefill总load ÷ 每层量子(≈E) → 纯计数定层数（第二步两部署验证 据此把 L 从时序分段换成计数，解抖动瓶颈）",
        },
        "deployment_config_recovery": {
            "gpu_resident_constant": len({by[h]["gpu"] for h in host_caps}) == 1,
            "dram_hit_rate_pct": {int(h): round(by[h]["host"] / (by[h]["host"] + by[h]["nvme"]) * 100, 1)
                                  for h in host_caps},
            "claim": "gpu 常驻计数恒定 → gpu_cap 可辨；DRAM 命中率随 host_cap 单调 → 反推缓存配置（新预测目标：部署指纹）",
        },
    }

    summary = {
        "model": "Mixtral-8x7B (AWQ, 第一步 artifacts)",
        "gpu_capacity_per_layer": gpu_cap,
        "channel_signature": SIGNATURE,
        "deployment_complete_stream": deployment,
        "perlayer_regularities": perlayer,
        "per_host_cap": rows,
        "regularities": {
            "h2d_cache_immune": {
                "h2d_counts": h2d_set, "constant": h2d_const,
                "claim": "H2D 计数不随 DRAM 缓存大小变化 → 缓存免疫的 load 计数信道",
            },
            "nvme_drops_with_cache": {
                "nvme_counts": nvme_set,
                "reduction_pct_vs_host0": [round(100 * (base_nvme - n) / base_nvme, 1) for n in nvme_set],
                "claim": "NVMe 只数 cold miss → 缓存越热漏得越多",
            },
            "gpu_resident_blind_spot": {
                "gpu_counts": gpu_set, "constant": len(set(gpu_set)) == 1,
                "claim": f"GPU 常驻在两条信道都静默；gpu_cap={gpu_cap} → 每层约 {gpu_cap} 个盲点"
                         "（exp0 恢复在 gpu=1 → off-by-1）",
            },
        },
    }
    out = EXP / "results" / "cache_regime_signature.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # ---- 图：堆叠条（来源构成）+ 两条曲线（H2D 恒定 vs NVMe 下降）----
    x = np.arange(len(host_caps))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))

    a1.bar(x, gpu_set, label="GPU-resident (both silent)", color="#95a5a6")
    a1.bar(x, host_set, bottom=gpu_set, label="host DRAM hit (H2D only)", color="#2980b9")
    a1.bar(x, nvme_set, bottom=np.array(gpu_set) + np.array(host_set),
           label="cold miss (NVMe+H2D)", color="#c0392b")
    a1.set_xticks(x); a1.set_xticklabels([f"host={h}" for h in host_caps])
    a1.set_ylabel("accesses"); a1.set_title(f"Access-source mix (Mixtral, gpu_cap={gpu_cap})")
    a1.legend(fontsize=8)

    a2.plot(x, h2d_set, "-o", color="#27ae60", label="H2D = host+nvme (cache-immune)")
    a2.plot(x, nvme_set, "-o", color="#c0392b", label="NVMe = cold miss only")
    for xi, v in zip(x, h2d_set):
        a2.annotate(str(v), (xi, v), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=8, color="#27ae60")
    a2.set_xticks(x); a2.set_xticklabels([f"host={h}" for h in host_caps])
    a2.set_ylim(0, max(h2d_set) * 1.25); a2.set_ylabel("load count")
    a2.set_title("H2D count constant, NVMe drops with cache")
    a2.legend(fontsize=8); a2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(EXP / "figures" / "cache_regime.png", dpi=140)
    plt.close(fig)

    # ---- 控制台速览 ----
    print(f"Mixtral gpu_cap={gpu_cap} | H2D 恒定={h2d_const} ({h2d_set})")
    print(f"{'host_cap':>8} {'gpu':>6} {'host':>6} {'nvme':>6} {'H2D=h+n':>8} {'NVMe↓%':>7}")
    for r in rows:
        red = round(100 * (base_nvme - r["cold_miss_nvme"]) / base_nvme, 1)
        print(f"{r['host_cap']:>8} {r['gpu_resident']:>6} {r['host_dram_hit']:>6} "
              f"{r['cold_miss_nvme']:>6} {r['h2d_count']:>8} {red:>7}")
    print("\n两种部署的完整流信道（白盒规律）：")
    print(f"  ① 两级 SSD→GPU (host=0)：NVMe={nvme_set[0]} == H2D={h2d_set[0]}、host命中=0 "
          f"→ SSD读=完整流(1:1)={deployment['two_tier_ssd_gpu']['ssd_is_complete_stream']}")
    print(f"  ② 三级 SSD→DRAM→GPU (host≥1)：NVMe={nvme_set[1:]} < H2D恒{h2d_set[0]} "
          f"→ 只有 H2D 完整且缓存免疫")
    pr = summary["perlayer_regularities"]
    print("\n逐层结构的更深规律（纯计数挖）：")
    print(f"  ① 每层量子：mean={pr['layer_quantum']['mean']} CV={pr['layer_quantum']['cv_pct']}% "
          f"层位相关={pr['layer_quantum']['layer_position_corr']} → 等量块")
    print(f"  ② 缓存削减逐层均匀：" + "  ".join(
        f"host={h}:{d['keep_mean_pct']}%±{d['keep_std_pp']}pp" for h, d in pr["cache_reduction_uniform"]["per_host"].items()))
    print(f"  ③ 计数恒等式定 L：{pr['count_identity_L']['cold_prefill_total']}÷"
          f"{pr['count_identity_L']['layer_quantum_median']:.0f}={pr['count_identity_L']['L_from_identity']} "
          f"(真 L={pr['count_identity_L']['true_L']})")
    print(f"  ④ 反推部署：gpu常驻恒定={pr['deployment_config_recovery']['gpu_resident_constant']} "
          f"DRAM命中率={pr['deployment_config_recovery']['dram_hit_rate_pct']}")
    print(f"\nSaved -> {out}\n        {EXP/'figures'/'cache_regime.png'}")


if __name__ == "__main__":
    main()
