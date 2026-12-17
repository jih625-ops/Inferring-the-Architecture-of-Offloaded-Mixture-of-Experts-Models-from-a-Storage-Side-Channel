#!/usr/bin/env python3
"""probe_e2e · 仅凭攻击者探针的 MoE 架构恢复器（最终版，单文件）。

输入只有攻击者可见的两条探针轨迹重建出的事件：H2D 拷贝事件（start/end/估计字节）与 NVMe
读事件（start/end）。**不读取任何 oracle**（真值、路由、阶段、缓存容量、步界）。恢复链：

  ① regime      —— 由可见 NVMe 事件数 / H2D 事件数之比估 DRAM 命中率：>~15% 判三级，否则两级。
  ② 有无 shared —— 1D 高斯混合 BIC 判字节是否双峰 + **结构约束**：always-on 共享专家每层恰加载
                   一次，故其在加载里的占比 ≈ 1/period = 1/(k+1)；据此接受/拒绝。
  ③ L / E下界 / k —— 按 regime 选干净通道，用**解码层周期**（= k + shared）解 L、k。

两处使识别成立的信号处理：
  * **按 regime 选干净通道 + 解码周期**：2 级（SSD→GPU）每次加载都有响亮等间距的 SSD 读，层边界
    留下周期性间隙 → 解码周期干净，直接得 k、L；3 级 DRAM 命中吸收逐层节律、周期消失 → 回退计数模型。
    一次加载 = 长 NVMe 读 + 紧随等字节的短 H2D 拷贝（nvme_bytes==h2d_bytes）；2 级下据此由响亮的
    NVMe 读合成 H2D 事件救回 H2D 召回，并由两条时长各乘自标定带宽取均值压 size MAPE。
  * **跨 run 池化周期**：同模型同部署的 N 次 run 是同一架构的 N 次独立采样，把各 run 解码区相邻
    加载间隙的自相关**逐 lag 平均**，信噪比随 √N 提升，边界性模型的周期峰更易浮现。

识别性边界（物理，非算法）：解开 L 与 k 需要一个可解析的层周期，只在 2 级且专家足够大时干净存在；
专家太小被 ~160µs NVMe 采样淹没的模型（及任意 3 级）层周期不可解 → 回退计数模型。所有阈值只在
**Mixtral（开发集）** 标定后冻结，再盲验其余四个模型；1/period 带与 BIC 判据为推导/结构性常量，
不含任何按模型的分支或测试模型信息。T（生成 token 数）来自查询协议，是攻击者已知量，非 oracle。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))              # 便于以隔离模式运行时 import 同目录评分器 analyze
MODEL_KEYS = ["mixtral", "qwen", "olmoe", "deepseek", "granite"]
# 每个模型一个实验文件夹，命名与 crossmodel/ 一致（exp1_mixtral … exp5_granite）
EXP_DIR = {"mixtral": "exp1_mixtral", "qwen": "exp2_qwen", "olmoe": "exp3_olmoe",
           "deepseek": "exp4_deepseek", "granite": "exp5_granite"}

# ----------------------------------------------------------------- 冻结标定常量（仅 Mixtral 开发集 + 推导常量）
_CAL = {
    # L 增益：L_raw = D/((T-1)*p) 因 gpu_cap=1 的 GPU 常驻专家复用 + 探针采样漏检而系统性少算 ~2-4%。
    # Mixtral 2 级 32 次 L_raw 均值 31.27，真值 32 → 增益 = 32/31.27。gpu_cap=1 与 O_DIRECT 采样是
    # 固定部署/硬件属性，故该小增益跨模型近似不变（qwen/deepseek 盲验后正好落在精确值）。
    "L_decode_gain": 1.0234,
    # 解码周期自相关：lag 搜索上限与显著性门限。Mixtral 解码周期=2，自相关 lag2≈0.48≫0.15；
    # 大 k 模型 (olmoe/granite k=8) 的真周期≤9，故 max_lag=16 足够且不致误锁谐波。
    "period_max_lag": 16,
    "period_min_corr": 0.15,
    # NVMe 读带宽（字节/ms）：攻击者可用自有 O_DIRECT 基准独立测得；此处以 Mixtral 开发集 91.5MB 专家
    # 的读时长中位数反推作为替身。用于字节双估计合并。
    "nvme_bytes_per_ms": 7071580.0,
    # H2D 时长→字节的采样展宽反卷积乘子：Mixtral 2 级 H2D size MAPE≈0.24（高估），乘 1/1.24 校正；
    # 3 级 H2D 不高估，故反卷积仅作用于 2 级（regime 可观测，非按模型）。
    "h2d_deconv_2tier": 1.0 / 1.24,
    "h2d_deconv_3tier": 1.0,
    # NVMe 读分辨下限 (ms)：O_DIRECT 采样周期中位 ~164µs，短于此的读时长被采样淹没、字节不可估。
    "nvme_resolve_floor_ms": 0.5,
    # 跨 run 池化自相关显著性门限：池化把噪声按 √N 压下，故可比单 run 的 0.15 略低，给边界模型留浮现空间。
    "pool_min_corr": 0.12,
    "pool_max_lag": 16,
    # 双峰判据：BIC 改善超过该余量才认双峰；big/small 几何均值比需 ≥1.5（结构性）。
    "gmm_bic_margin": 6.0,
    "shared_ratio_min": 1.5,
    # 结构带：shared 每层一次 → frac_big ≈ 1/period。接受区间 [lo/p, hi/p]（推导，非拟合测试模型）。
    "shared_frac_band": (0.40, 1.70),
    # 周期缺失时的保守双峰占比上限（纯几何：shared 恒为少数，无 1/p 可用时取 0.33 作宽松上界）。
    "shared_frac_cap_noperiod": 0.33,
}

PR_BW_H2D = json.loads((HERE / "calibration.json").read_text())["bandwidth_bytes_per_ms"]


# ================================================================= 事件检测（共享底层）
def otsu_log_threshold(values: np.ndarray) -> float:
    """对数域 Otsu 阈值：把慢采样/大搬运从主峰里分出来。"""
    x = np.log(np.maximum(np.asarray(values, dtype=float), 1.0))
    x = x[np.isfinite(x)]
    if x.size == 0 or x.std() == 0:
        return float(np.exp(x.max())) if x.size else 1.0
    hist, edges = np.histogram(x, bins=128)
    weights0 = np.cumsum(hist)
    weights1 = hist.sum() - weights0
    centers = (edges[1:] + edges[:-1]) / 2
    sum0 = np.cumsum(hist * centers)
    mean0 = sum0 / np.maximum(weights0, 1)
    mean1 = (sum0[-1] - sum0) / np.maximum(weights1, 1)
    between = weights0 * weights1 * (mean0 - mean1) ** 2
    return float(np.exp(centers[int(np.argmax(between[:-1]))]))


def detect_events(t_ns: np.ndarray, lat_us: np.ndarray, *, channel: str,
                  idle_tolerance: int = 2) -> dict:
    """全局无标注 Otsu 阈值标慢采样，按**连续性**合并为一次搬运事件。

    关键：一次搬运 = 一串慢采样，中间不被“空闲(快)采样”打断。两个慢采样只要中间夹着的
    快采样不超过 idle_tolerance 个，就算同一次搬运；一旦出现成片快采样(真正空闲)即封口。"""
    t = np.asarray(t_ns, dtype=np.int64)
    lat = np.asarray(lat_us, dtype=float)
    order = np.argsort(t)
    t, lat = t[order], lat[order]
    threshold = otsu_log_threshold(lat)
    is_slow = lat > threshold
    groups: list[dict] = []
    cur = None
    fast_run = 0
    for i in range(len(t)):
        if is_slow[i]:
            start = int(t[i]); end = start + int(lat[i] * 1000)
            if cur is None:
                cur = {"start_ns": start, "end_ns": end, "slow_samples": 1,
                       "max_probe_us": float(lat[i])}
            else:
                cur["end_ns"] = max(cur["end_ns"], end)
                cur["slow_samples"] += 1
                cur["max_probe_us"] = max(cur["max_probe_us"], float(lat[i]))
            fast_run = 0
        else:
            if cur is not None:
                fast_run += 1
                if fast_run > idle_tolerance:
                    groups.append(cur); cur = None; fast_run = 0
    if cur is not None:
        groups.append(cur)
    # 每次真实搬运都 >=2 个慢采样；PCIe 再加相对幅度门限(1.5×阈值)挡掉空闲抖动误报。
    events = [g for g in groups if g["slow_samples"] >= 2 and
              (channel != "pcie" or g["max_probe_us"] >= 1.5 * threshold)]
    return {"threshold_us": threshold, "n_raw_groups": len(groups), "events": events}


def active_cluster(events: list[dict]) -> list[dict]:
    """丢掉落在密集推理区间之外的孤立事件（前导/收尾空采）。"""
    if not events:
        return []
    chunks: list[list[dict]] = [[events[0]]]
    for event in events[1:]:
        if event["start_ns"] - chunks[-1][-1]["end_ns"] > 100_000_000:
            chunks.append([])
        chunks[-1].append(event)
    return max(chunks, key=len)


# ================================================================= 周期 / 间隙（计数模型回退用）
def pair_nvme_to_h2d(h2d: list[dict], nvme: list[dict]) -> list[float]:
    """把 SSD 读突发与紧随其后的 H2D 搬运配对，返回每个 H2D 前的下盘耗时(ms)。"""
    durations = [0.0] * len(h2d)
    j = 0
    for i, event in enumerate(h2d):
        while j < len(nvme) and nvme[j]["end_ns"] < event["start_ns"] - 30_000_000:
            j += 1
        if j < len(nvme) and 0 <= event["start_ns"] - nvme[j]["end_ns"] <= 30_000_000:
            durations[i] = (nvme[j]["end_ns"] - nvme[j]["start_ns"]) / 1e6
            j += 1
    return durations


def estimate_period(h2d: list[dict], nvme: list[dict], *, max_lag: int,
                    min_corr: float, subtract_disk: bool) -> tuple[int | None, dict]:
    """相邻 H2D 间隙序列的自相关首个显著局部峰 = 基周期（而非其倍数）。"""
    if len(h2d) < 24:
        return None, {}
    disk_ms = pair_nvme_to_h2d(h2d, nvme) if subtract_disk else [0.0] * len(h2d)
    gaps = np.asarray([(h2d[i]["start_ns"] - h2d[i - 1]["end_ns"]) / 1e6 - disk_ms[i]
                       for i in range(1, len(h2d))], dtype=float)
    gaps = np.clip(gaps, *np.percentile(gaps, [2, 98]))
    if gaps.std() < 0.01:
        return None, {}
    max_lag = min(max_lag, len(gaps) - 2)
    scores = {}
    for lag in range(1, max_lag + 2):
        a, b = gaps[:-lag], gaps[lag:]
        scores[lag] = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else 0.0
    for lag in range(2, max_lag + 1):
        if scores[lag] > min_corr and scores[lag] > scores[lag - 1] and scores[lag] >= scores[lag + 1]:
            return lag, {str(k): round(v, 3) for k, v in scores.items()}
    return None, {str(k): round(v, 3) for k, v in scores.items()}


def experts_per_layer_fallback(h2d: list[dict]) -> int | None:
    """E下界回退：把远大于常态的间隙当作层边界，返回层间事件数的众数。"""
    if len(h2d) < 24:
        return None
    gaps = np.asarray([(h2d[i]["start_ns"] - h2d[i - 1]["end_ns"]) / 1e6
                       for i in range(1, len(h2d))], dtype=float)
    hi = float(np.percentile(gaps, 90))
    if hi <= 0:
        return None
    runs, cur = [], 1
    for g in gaps:
        if g >= hi:
            runs.append(cur); cur = 1
        else:
            cur += 1
    runs.append(cur)
    runs = [r for r in runs if r >= 2]
    if not runs:
        return None
    from collections import Counter
    return int(Counter(runs).most_common(1)[0][0])


# ================================================================= shared 判定（字节双峰，回退用）
def detect_shared(h2d: list[dict]) -> tuple[bool, float, float, float]:
    """按估计字节双峰判有无 shared expert。返回 (shared?, 字节阈值, big/small 比, big 占比)。
    仅在无可解析层周期时作回退；可解析周期时由 detect_shared_bimodal 以结构约束判定。"""
    b = np.asarray([float(e.get("estimated_bytes") or (e["end_ns"] - e["start_ns"])) for e in h2d],
                   dtype=float)
    if b.size == 0 or b.std() == 0:
        return False, float(b.max()) + 1.0 if b.size else 1.0, 1.0, 0.0
    thr = otsu_log_threshold(b)
    big = b > thr
    small = ~big
    if not big.any() or not small.any():
        return False, thr, 1.0, float(big.mean())
    ratio = float(np.median(b[big]) / np.median(b[small])) if np.median(b[small]) else 1.0
    frac_big = float(big.mean())
    return bool(ratio > 1.5 and frac_big <= 0.25), thr, round(ratio, 2), round(frac_big, 3)


# ================================================================= 计数模型（无周期回退）
def _recover_routed(routed: list[dict], disk: list[dict], output_tokens: int,
                    *, max_missing: float = 0.10) -> dict:
    """对 routed-only 事件恢复 L / E下界 / k（无可解析周期时的计数回退）。"""
    n = len(routed)
    head_n = min(128, n // 3)
    E_lb, pre_ac = estimate_period(routed[:head_n], disk, max_lag=80,
                                   min_corr=0.25, subtract_disk=False)
    if E_lb is None:
        E_lb = experts_per_layer_fallback(routed[:head_n]) or experts_per_layer_fallback(routed)
        pre_ac = {"fallback": "gap_layer_boundary"}
    if E_lb is None or output_tokens < 2:
        return {"status": "prefill_period_unresolved", "L": None, "E_lower_bound": E_lb,
                "k": None, "phase_index": None, "prefill_period_autocorr": pre_ac}
    gaps = np.asarray([(routed[i]["start_ns"] - routed[i - 1]["end_ns"]) / 1e6
                       for i in range(1, n)], dtype=float)
    candidates = []
    lo = max(2 * E_lb, 48)
    hi = min(n - 48, max(500, int(n * 0.9)))
    for cp in range(lo, max(lo + 1, hi)):
        L = math.ceil(cp / E_lb)
        prefill_missing = (L * E_lb - cp) / (L * E_lb)
        if prefill_missing > max_missing:
            continue
        left, right = gaps[:cp - 1], gaps[cp:]
        if len(left) < 2 or len(right) < 2:
            continue
        denom = math.sqrt(left.var() / len(left) + right.var() / len(right))
        if denom <= 0:
            continue
        change_z = abs(float(left.mean() - right.mean())) / denom
        for k_candidate in range(1, min(E_lb, 16) + 1):
            possible = L * (E_lb + (output_tokens - 1) * k_candidate)
            missing = (possible - n) / possible
            if 0 <= missing <= max_missing:
                candidates.append((change_z - 10 * missing, cp, L, k_candidate, missing, change_z))
    if not candidates:
        return {"status": "count_model_unresolved", "L": None, "E_lower_bound": E_lb,
                "k": None, "phase_index": None, "prefill_period_autocorr": pre_ac}
    _, phase_index, L, k, missing_frac, change_z = max(candidates)
    return {"status": "ok", "L": L, "E_lower_bound": E_lb, "k": k,
            "phase_index": phase_index, "phase_change_z": round(change_z, 3),
            "missing_load_fraction_est": round(missing_frac, 4),
            "prefill_period_autocorr": pre_ac}


def fuse_channels(h2d: list[dict], ssd: list[dict]) -> list[dict]:
    """把两条通道**融合**成一条尽量完整的加载事件流（回退恢复与 shared 判定用）。"""
    fused = [dict(e, _src="h2d") for e in h2d]
    for n in ssd:
        matched = any(-5_000_000 <= h["start_ns"] - n["end_ns"] <= 40_000_000 for h in h2d)
        if not matched:
            dur = n["end_ns"] - n["start_ns"]
            fused.append({"start_ns": n["end_ns"], "end_ns": n["end_ns"] + max(dur, 1),
                          "slow_samples": n.get("slow_samples", 2), "_src": "nvme"})
    fused.sort(key=lambda e: e["start_ns"])
    deduped: list[dict] = []
    for e in fused:
        if deduped and e["start_ns"] - deduped[-1]["start_ns"] < 80_000:
            deduped[-1]["end_ns"] = max(deduped[-1]["end_ns"], e["end_ns"])
        else:
            deduped.append(e)
    return deduped


def recover_architecture(pcie: list[dict], nvme: list[dict], output_tokens: int) -> dict:
    """融合双通道的计数模型恢复（无周期回退路径；也供评分器 analyze.py 复用）。"""
    h2d = active_cluster(pcie)
    ssd = active_cluster(nvme)
    n_pcie, n_nvme = len(h2d), len(ssd)
    if max(n_pcie, n_nvme) < 24:
        return {"status": "insufficient_events", "L": None, "E_lower_bound": None,
                "k": None, "shared": None, "regime": None, "size_ratio": None,
                "n_h2d": n_pcie, "n_routed": 0, "n_shared": 0, "n_nvme": n_nvme,
                "n_loads": 0, "primary_channel": None}
    loads = fuse_channels(h2d, ssd)
    n_from_nvme = sum(e.get("_src") == "nvme" for e in loads)
    nvme_ratio = n_nvme / max(n_pcie, n_nvme)
    regime = "2tier" if nvme_ratio >= 0.85 else "3tier"
    hit_frac = max(0.0, 1.0 - nvme_ratio)
    shared, thr, ratio, frac_big = detect_shared(loads)

    def ebytes(e):
        return float(e.get("estimated_bytes") or (e["end_ns"] - e["start_ns"]))
    routed = [e for e in loads if ebytes(e) <= thr] if shared else loads
    shared_ev = [e for e in loads if ebytes(e) > thr] if shared else []

    core = _recover_routed(routed, ssd, output_tokens)
    out = {"status": core["status"], "L": core.get("L"),
           "E_lower_bound": core.get("E_lower_bound"), "k": core.get("k"),
           "shared": bool(shared), "size_ratio": ratio, "shared_frac": frac_big,
           "regime": regime, "dram_hit_fraction_est": round(hit_frac, 4),
           "n_h2d": n_pcie, "n_nvme": n_nvme, "n_loads_fused": len(loads),
           "n_loads_from_nvme": n_from_nvme, "n_routed": len(routed), "n_shared": len(shared_ev),
           "phase_index": core.get("phase_index"),
           "phase_change_z": core.get("phase_change_z"),
           "missing_load_fraction_est": core.get("missing_load_fraction_est"),
           "prefill_period_autocorr": core.get("prefill_period_autocorr"),
           "assumption": f"attacker knows {output_tokens} generated tokens from the query protocol"}
    return out


# ================================================================= 解码层周期 / 相位
def _clip(gaps: np.ndarray) -> np.ndarray:
    return np.clip(gaps, *np.percentile(gaps, [2, 98]))


def decode_layer_period(starts: np.ndarray, *, tail_frac: float = 1.0 / 3.0) -> int | None:
    """解码区层周期 = k + shared：取事件流后 2/3（解码主导），对相邻 start 间隙做自相关，
    返回首个显著局部峰的 lag（白盒：每层 k 个 routed + 可能 1 个 shared）。"""
    if len(starts) < 40:
        return None
    s = np.sort(starts)
    s = s[int(len(s) * tail_frac):]
    gaps = np.diff(s) / 1e6
    if len(gaps) < 6 or gaps.std() < 1e-6:
        return None
    g = _clip(gaps)
    if g.std() < 1e-6:
        return None
    max_lag = min(_CAL["period_max_lag"], len(g) - 2)
    ac = {}
    for lag in range(1, max_lag + 1):
        a, b = g[:-lag], g[lag:]
        ac[lag] = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else 0.0
    mc = _CAL["period_min_corr"]
    for lag in range(2, max_lag):
        if ac.get(lag, 0) > mc and ac[lag] > ac[lag - 1] and ac[lag] >= ac.get(lag + 1, 0):
            return lag
    return None


def phase_split(starts: np.ndarray) -> int:
    """预填充→解码相位切点：在中段 [10%,70%] 搜索使相邻 start 间隙均值变化最显著 (z) 的下标。"""
    g = np.diff(np.sort(starts)) / 1e6
    n = len(g)
    best, bz = max(20, int(n * 0.1)), -1.0
    for c in range(max(20, int(n * 0.1)), max(21, int(n * 0.7))):
        l, r = g[:c], g[c:]
        if len(l) < 2 or len(r) < 2:
            continue
        d = math.sqrt(l.var() / len(l) + r.var() / len(r))
        if d <= 0:
            continue
        z = abs(float(l.mean() - r.mean())) / d
        if z > bz:
            bz, best = z, c
    return best


# ================================================================= 每加载模板配对 / 字节
def pair_loads(nvme: list[dict], h2d: list[dict], *, window_ns: int = 40_000_000) -> list[dict]:
    """把每个 NVMe 读与其后 window 内最近的 H2D 拷贝配对（一次加载的两段）。
    返回 (配对列表 {nvme, h2d or None}, 未配对 H2D)；用于去串扰 + 合成 H2D + 字节双估计。"""
    h2d_sorted = sorted(h2d, key=lambda e: e["start_ns"])
    pairs, j = [], 0
    used = [False] * len(h2d_sorted)
    for n in sorted(nvme, key=lambda e: e["start_ns"]):
        match = None
        while j < len(h2d_sorted) and h2d_sorted[j]["start_ns"] < n["end_ns"] - 5_000_000:
            j += 1
        jj = j
        while jj < len(h2d_sorted) and h2d_sorted[jj]["start_ns"] <= n["end_ns"] + window_ns:
            if not used[jj] and h2d_sorted[jj]["start_ns"] >= n["end_ns"] - 5_000_000:
                match = jj
                break
            jj += 1
        if match is not None:
            used[match] = True
            pairs.append({"nvme": n, "h2d": h2d_sorted[match]})
        else:
            pairs.append({"nvme": n, "h2d": None})
    unpaired_h2d = [h for i, h in enumerate(h2d_sorted) if not used[i]]
    return pairs, unpaired_h2d


def combined_bytes(nvme_dur_ms: float | None, h2d_dur_ms: float | None,
                   regime: str = "2tier") -> float | None:
    """nvme_bytes==h2d_bytes → 两时长各乘自标定带宽得同一字节的两估计，取均值。
    H2D 估计先做（按 regime 的）采样展宽反卷积。NVMe 读若短于分辨下限（被采样淹没）则弃用该估计。"""
    est = []
    if h2d_dur_ms is not None and h2d_dur_ms > 0:
        deconv = _CAL["h2d_deconv_2tier"] if regime == "2tier" else _CAL["h2d_deconv_3tier"]
        est.append(h2d_dur_ms * PR_BW_H2D * deconv)
    if nvme_dur_ms is not None and nvme_dur_ms >= _CAL["nvme_resolve_floor_ms"]:
        est.append(nvme_dur_ms * _CAL["nvme_bytes_per_ms"])
    return float(np.mean(est)) if est else None


def synth_h2d_from_nvme(nvme: list[dict], h2d: list[dict]) -> list[dict]:
    """2 级下每次加载都有 NVMe 读 + 紧随的 H2D，但 H2D 探针被 PCIe 串扰淹没 → 漏检。
    对每个未配到 H2D 的 NVMe 读，按模板在读结束后合成一个 H2D 事件（等字节，由 NVMe 时长估字节）。"""
    pairs, unpaired_h2d = pair_loads(nvme, h2d)
    out = []

    def emit(start, end, slow, cb, src):
        ev = {"start_ns": start, "end_ns": end, "slow_samples": slow, "_src": src}
        if cb is not None:
            ev["estimated_bytes"] = round(cb)
        out.append(ev)

    for p in pairs:
        n, h = p["nvme"], p["h2d"]
        ndur = (n["end_ns"] - n["start_ns"]) / 1e6
        if h is not None:
            hdur = (h["end_ns"] - h["start_ns"]) / 1e6
            emit(h["start_ns"], h["end_ns"], h.get("slow_samples", 2),
                 combined_bytes(ndur, hdur, "2tier"), "h2d")
        else:
            est = ndur * _CAL["nvme_bytes_per_ms"]
            hdur_ns = int(est / PR_BW_H2D * 1e6)
            emit(n["end_ns"] + 7_000, n["end_ns"] + 7_000 + max(hdur_ns, 1), 2,
                 combined_bytes(ndur, None, "2tier"), "synth")
    for h in unpaired_h2d:
        hdur = (h["end_ns"] - h["start_ns"]) / 1e6
        emit(h["start_ns"], h["end_ns"], h.get("slow_samples", 2),
             combined_bytes(None, hdur, "2tier"), "h2d")
    out.sort(key=lambda e: e["start_ns"])
    return out


# ================================================================= 周期法恢复入口
def recover_architecture_period(pcie: list[dict], nvme: list[dict], output_tokens: int) -> dict:
    """regime/shared 的基线判定沿用字节法；L/E/k 在 2 级用解码周期法（干净通道=NVMe），
    周期缺失时回退计数模型（见 recover_architecture）。"""
    h2d = active_cluster(pcie)
    ssd = active_cluster(nvme)
    n_pcie, n_nvme = len(h2d), len(ssd)

    if max(n_pcie, n_nvme) < 24:
        base = recover_architecture(pcie, nvme, output_tokens)
        base["decoder"] = "fallback_insufficient"
        return base
    nvme_ratio = n_nvme / max(n_pcie, n_nvme)
    regime = "2tier" if nvme_ratio >= 0.85 else "3tier"

    loads_for_shared = fuse_channels(h2d, ssd)
    shared, _thr, ratio, frac_big = detect_shared(loads_for_shared)
    sh = 1 if shared else 0

    if regime == "3tier":
        # 三级稳态：decode 段 H2D 计数 cache-immune（命中 DRAM 仍要 H2D 拷进 GPU），= L*k；
        # prefill 段 H2D = L*E。单条稳态轨迹只能给这两个乘积，不能单独拆出 L/E/k；
        # 拆分需要冷启动(=二级)窗口里观测到的 L（见 Expert_profiling Exp02 推导）。
        hs = np.sort(np.array([e["start_ns"] for e in h2d], dtype=np.int64))
        cp3 = phase_split(hs) if len(hs) >= 40 else len(hs) // 3
        prefill_h2d = int(cp3)
        decode_h2d = int(len(hs) - cp3)
        Lk = int(round(decode_h2d / (output_tokens - 1))) if output_tokens >= 2 else None
        return {"status": "ok_3tier_counts", "L": None, "E_lower_bound": None,
                "E_estimate": None, "k": None, "shared": bool(shared),
                "size_ratio": ratio, "shared_frac": frac_big, "regime": regime,
                "dram_hit_fraction_est": round(max(0.0, 1 - nvme_ratio), 4),
                "n_h2d": n_pcie, "n_nvme": n_nvme, "n_loads_fused": len(loads_for_shared),
                "n_routed": len(h2d), "n_shared": 0,
                "Lk_product": Lk, "prefill_h2d": prefill_h2d, "decode_h2d": decode_h2d,
                "decoder": "3tier_cache_immune", "decode_period": None,
                "assumption": (f"3-tier steady state: decode-H2D/(T-1)=L*k is cache-immune; "
                               f"L/E/k separate only with a cold-start (2-tier) observation of L "
                               f"(attacker knows T={output_tokens} from the query protocol)")}

    base = recover_architecture(pcie, nvme, output_tokens)   # 回退与对比基线
    use_period = (regime == "2tier")
    channel = ssd if regime == "2tier" else h2d
    period = decode_layer_period(np.array([e["start_ns"] for e in channel], dtype=np.int64)) if use_period else None

    if period is None or period <= sh or output_tokens < 2:
        out = dict(base)
        out["regime"] = regime
        out["shared"] = bool(shared)
        out["decoder"] = "fallback_no_period"
        out["decode_period"] = period
        return out

    k = period - sh
    starts = np.sort(np.array([e["start_ns"] for e in channel], dtype=np.int64))
    cp = phase_split(starts)
    P = cp
    D = len(starts) - cp
    L = int(round(_CAL["L_decode_gain"] * D / ((output_tokens - 1) * period)))
    pre_period = decode_layer_period(starts[:max(cp, 6)], tail_frac=0.0)
    if pre_period is not None and pre_period > period and pre_period - sh >= k:
        E_est = pre_period - sh
        e_src = "prefill_period"
    else:
        E_est = int(round(P / max(D, 1) * (output_tokens - 1) * period - sh))
        e_src = "recall_free_ratio"
    E_est = max(E_est, k)

    return {"status": "ok", "L": L, "E_lower_bound": E_est, "E_estimate": E_est, "k": k,
            "shared": bool(shared), "size_ratio": ratio, "shared_frac": frac_big,
            "regime": regime, "dram_hit_fraction_est": round(max(0.0, 1 - nvme_ratio), 4),
            "n_h2d": n_pcie, "n_nvme": n_nvme, "n_loads_fused": len(loads_for_shared),
            "n_routed": len(channel), "n_shared": 0,
            "decoder": "period", "decode_period": period, "phase_index": cp,
            "E_source": e_src, "prefill_loads": P, "decode_loads": D,
            "assumption": f"attacker knows {output_tokens} generated tokens from the query protocol"}


def infer_one(path: Path, output_tokens: int) -> dict:
    """只读攻击者 NPZ → 事件流 + 架构（含字节救召回与双估计）。"""
    with np.load(path) as raw:
        p = detect_events(raw["pcie_t_ns"], raw["pcie_lat_us"], channel="pcie")
        n = detect_events(raw["nvme_t_ns"], raw["nvme_lat_us"], channel="nvme")
    for e in p["events"]:
        e["estimated_bytes"] = round((e["end_ns"] - e["start_ns"]) / 1e6 * PR_BW_H2D)
    h2d_clustered = active_cluster(p["events"])
    ssd_clustered = active_cluster(n["events"])
    arch = recover_architecture_period(p["events"], n["events"], output_tokens)
    regime = arch.get("regime", "3tier")
    h2d_sparse = len(h2d_clustered) < 0.5 * len(ssd_clustered)
    if regime == "2tier" and len(ssd_clustered) >= 24 and h2d_sparse:
        p_events_scored = synth_h2d_from_nvme(ssd_clustered, h2d_clustered)
    else:
        pairs, _ = pair_loads(ssd_clustered, h2d_clustered)
        bythash = {}
        for pr in pairs:
            if pr["h2d"] is not None:
                ndur = (pr["nvme"]["end_ns"] - pr["nvme"]["start_ns"]) / 1e6
                hdur = (pr["h2d"]["end_ns"] - pr["h2d"]["start_ns"]) / 1e6
                cb = combined_bytes(ndur, hdur, regime)
                if cb is not None:
                    bythash[pr["h2d"]["start_ns"]] = round(cb)
        p_events_scored = []
        for e in h2d_clustered:
            hdur = (e["end_ns"] - e["start_ns"]) / 1e6
            ev = {**e}
            eb = bythash.get(e["start_ns"])
            if eb is None:
                cb = combined_bytes(None, hdur, regime)
                eb = round(cb) if cb is not None else None
            if eb is not None:
                ev["estimated_bytes"] = eb
            p_events_scored.append(ev)
    return {"id": path.stem, "architecture": arch,
            "pcie": {"events": p_events_scored, "threshold_us": p["threshold_us"]},
            "nvme": {"events": n["events"], "threshold_us": n["threshold_us"]}}


# ================================================================= 每 run 特征（跨 run 池化用）
def run_features(path: Path):
    with np.load(path) as raw:
        p = detect_events(raw["pcie_t_ns"], raw["pcie_lat_us"], channel="pcie")
        n = detect_events(raw["nvme_t_ns"], raw["nvme_lat_us"], channel="nvme")
    for e in p["events"]:
        e["estimated_bytes"] = round((e["end_ns"] - e["start_ns"]) / 1e6 * PR_BW_H2D)
    h2d = active_cluster(p["events"])
    ssd = active_cluster(n["events"])
    n_pcie, n_nvme = len(h2d), len(ssd)
    if max(n_pcie, n_nvme) < 24:
        return None
    regime = "2tier" if n_nvme / max(n_pcie, n_nvme) >= 0.85 else "3tier"
    channel = sorted((ssd if regime == "2tier" else h2d), key=lambda e: e["start_ns"])
    starts = np.array([e["start_ns"] for e in channel], dtype=np.int64)
    if regime == "2tier":
        byt = np.array([(e["end_ns"] - e["start_ns"]) / 1e6 * _CAL["nvme_bytes_per_ms"]
                        for e in channel], dtype=float)
    else:
        byt = np.array([float(e.get("estimated_bytes") or (e["end_ns"] - e["start_ns"]))
                        for e in channel], dtype=float)
    cp = phase_split(starts) if len(starts) >= 40 else len(starts) // 3
    return {"regime": regime, "starts": starts, "bytes": byt, "cp": int(cp)}


def _run_autocorr(starts: np.ndarray, cp: int, max_lag: int):
    s = starts[cp:]
    if len(s) < 8:
        return None
    gaps = np.diff(s) / 1e6
    if gaps.size < 6:
        return None
    gaps = np.clip(gaps, *np.percentile(gaps, [2, 98]))
    if gaps.std() < 1e-6:
        return None
    ac = np.full(max_lag + 1, np.nan)
    ml = min(max_lag, len(gaps) - 2)
    for lag in range(1, ml + 1):
        a, b = gaps[:-lag], gaps[lag:]
        if a.std() and b.std():
            ac[lag] = float(np.corrcoef(a, b)[0, 1])
    return ac


def pooled_period(feats: list[dict]):
    """逐 lag 平均各 run 的解码区自相关 → 首个显著局部峰 lag = 池化层周期。"""
    max_lag = _CAL["pool_max_lag"]
    stack = []
    for f in feats:
        ac = _run_autocorr(f["starts"], f["cp"], max_lag)
        if ac is not None:
            stack.append(ac)
    if not stack:
        return None, None
    mean_ac = np.nanmean(np.vstack(stack), axis=0)
    mc = _CAL["pool_min_corr"]
    for lag in range(2, max_lag):
        a, b, c = mean_ac[lag - 1], mean_ac[lag], mean_ac[lag + 1]
        if np.isfinite(b) and b > mc and (not np.isfinite(a) or b >= a) and (not np.isfinite(c) or b >= c):
            return int(lag), [round(float(x), 3) if np.isfinite(x) else None for x in mean_ac]
    return None, [round(float(x), 3) if np.isfinite(x) else None for x in mean_ac]


# ================================================================= 有原理的双峰 shared 判定
def _gmm2_bic(x: np.ndarray):
    """1D 两分量高斯混合 EM vs 单高斯的 BIC。返回 (bic1, bic2, big_frac, log_ratio)。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 8 or x.std() < 1e-9:
        return None
    mu0, var0 = x.mean(), x.var() + 1e-9
    ll1 = float(np.sum(-0.5 * np.log(2 * np.pi * var0) - (x - mu0) ** 2 / (2 * var0)))
    bic1 = -2 * ll1 + 2 * math.log(n)
    med = np.median(x)
    lo_m = x[x <= med].mean() if (x <= med).any() else med
    hi_m = x[x > med].mean() if (x > med).any() else med + 1e-3
    mu = np.array([lo_m, hi_m], float)
    var = np.array([max(x.var(), 1e-6)] * 2, float)
    w = np.array([0.5, 0.5])
    p0 = p1 = None
    for _ in range(200):
        p0 = w[0] * np.exp(-0.5 * (x - mu[0]) ** 2 / var[0]) / np.sqrt(2 * np.pi * var[0])
        p1 = w[1] * np.exp(-0.5 * (x - mu[1]) ** 2 / var[1]) / np.sqrt(2 * np.pi * var[1])
        s = p0 + p1 + 1e-300
        r0, r1 = p0 / s, p1 / s
        n0, n1 = r0.sum(), r1.sum()
        if n0 < 1e-6 or n1 < 1e-6:
            break
        w = np.array([n0 / n, n1 / n])
        mu = np.array([(r0 * x).sum() / n0, (r1 * x).sum() / n1])
        var = np.array([(r0 * (x - mu[0]) ** 2).sum() / n0 + 1e-6,
                        (r1 * (x - mu[1]) ** 2).sum() / n1 + 1e-6])
    ll2 = float(np.sum(np.log(p0 + p1 + 1e-300)))
    bic2 = -2 * ll2 + 5 * math.log(n)
    big = int(np.argmax(mu))
    return bic1, bic2, float(w[big]), float(mu[big] - mu[1 - big])


def detect_shared_bimodal(log_bytes: np.ndarray, period: int | None):
    """双峰(BIC) + 结构带(frac_big≈1/period)判有无 shared。period 缺失时退回纯几何少数判据。"""
    r = _gmm2_bic(log_bytes)
    if r is None:
        return False, {"reason": "unimodal_or_small"}
    bic1, bic2, big_frac, log_ratio = r
    bimodal = (bic2 < bic1 - _CAL["gmm_bic_margin"]) and (math.exp(log_ratio) >= _CAL["shared_ratio_min"])
    if period:
        lo, hi = _CAL["shared_frac_band"]
        structural = (lo / period) <= big_frac <= (hi / period)
        band = (round(lo / period, 3), round(hi / period, 3))
    else:
        structural = big_frac <= _CAL["shared_frac_cap_noperiod"]
        band = (0.0, _CAL["shared_frac_cap_noperiod"])
    info = {"bic1": round(bic1, 1), "bic2": round(bic2, 1), "bimodal": bimodal,
            "big_frac": round(big_frac, 3), "ratio": round(math.exp(log_ratio), 2),
            "period": period, "accept_band": band, "structural_ok": structural}
    return bool(bimodal and structural), info


# ================================================================= 主流程：infer + 池化覆盖 + 评分
def run_all(output_tokens: int = 12) -> None:
    import analyze                         # 延迟导入，避免与评分器的循环导入
    results = {}
    for key in MODEL_KEYS:
        mdir = HERE / EXP_DIR[key]
        files = sorted((mdir / "attacker").glob("run_*.npz"))
        if not files:
            print(f"skip {key}: no NPZ")
            continue

        # pass 1：每 run 特征 + 按恢复 regime 分组 → 跨 run 池化周期（2 级组）
        feats = {p: run_features(p) for p in files}
        g2 = [f for f in feats.values() if f and f["regime"] == "2tier"]
        p0, _pooled_ac = pooled_period(g2)

        # 有原理 shared 判定需要可解析层周期才能定义“每层”；周期缺失（物理 floor）→ 弃权、沿用回退 shared
        if g2 and p0 is not None:
            logb = np.log(np.concatenate([np.maximum(f["bytes"][f["cp"]:], 1.0) for f in g2]))
            shared_group, sh_info = detect_shared_bimodal(logb, p0)
        else:
            shared_group, sh_info = None, {"reason": "no_period_defer_to_count_model"}
        sh = 1 if shared_group else 0

        # pass 2：逐 run 预测，2 级有池化周期时用池化 k/L 覆盖
        preds = []
        for p in files:
            base = infer_one(p, output_tokens)
            arch = dict(base["architecture"])
            f = feats[p]
            if f and f["regime"] == "2tier" and p0 is not None and p0 > sh:
                D = len(f["starts"]) - f["cp"]
                arch["L"] = int(round(_CAL["L_decode_gain"] * D / ((output_tokens - 1) * p0)))
                arch["k"] = p0 - sh
                arch["shared"] = bool(shared_group)
                if arch.get("E_lower_bound") is not None:
                    arch["E_lower_bound"] = max(arch["E_lower_bound"], p0 - sh)
                    arch["E_estimate"] = arch["E_lower_bound"]
                arch["decoder"] = "period_pooled"
                arch["pooled_period"] = p0
            else:
                arch.setdefault("decoder", "fallback_no_period")
            base["architecture"] = arch
            preds.append(base)

        scored = [analyze.score_one(pr, json.loads((mdir / "oracle" / f"{pr['id']}.json").read_text()))
                  for pr in preds]
        agg = analyze.aggregate_model(scored)
        (mdir / "probe_predictions.json").write_text(json.dumps(preds, indent=2, default=float))
        (mdir / "probe_evaluation.json").write_text(json.dumps(scored, indent=2, ensure_ascii=False, default=float))
        (mdir / "summary.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False, default=float))
        results[key] = {"truth": agg["truth"], "L_compare_target": agg["L_compare_target"],
                        "pooled_period": p0, "shared": sh_info, "summary": agg}
        _print_model(key, agg, p0, sh_info)

    (HERE / "probe_recovery.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float))
    _print_headline(results)
    print(f"\nSaved {HERE / 'probe_recovery.json'}")


def _print_model(key, agg, p0, sh_info):
    tr = agg["truth"]; Lx = agg["L_compare_target"]
    rec = "有" if agg["cross_deployment"]["shared_recovered"] else "无"
    print(f"\n===== {key}  truth L*={Lx} E={tr['E']} k={tr['k']} shared={tr['shared']} | "
          f"pooled_period={p0} shared={sh_info.get('big_frac')}@{sh_info.get('accept_band')}->{rec} =====")
    print(f"{'':6}{'reg':>6}{'L_exact':>9}{'k_exact':>9}{'E_eq':>7}{'E_le':>7}{'sh_ok':>7}"
          f"{'reg_ok':>8}{'H2D_F1':>8}{'NVMe_F1':>8}{'sizeMAPE':>9}")
    for reg in ["2tier", "3tier"]:
        g = agg.get(reg)
        if not g:
            continue
        print(f"{'':6}{reg:>6}{g['L_exact']:>6}/{g['n']:<2}{g['k_exact']:>6}/{g['n']:<2}"
              f"{g['E_lb_eq_E']:>4}/{g['n']:<2}{g['E_lb_le_E']:>4}/{g['n']:<2}"
              f"{g['shared_correct']:>4}/{g['n']:<2}{g['regime_correct']:>5}/{g['n']:<2}"
              f"{str(g['h2d_f1_mean']):>8}{str(g['nvme_f1_mean']):>8}{str(g['h2d_size_mape_mean']):>9}")
    c = agg["cross_deployment"]
    if c.get("Lk_product_3tier") is not None:
        ok = lambda b: "✓" if b else "✗"
        print(f"{'':6}3级 cache-immune 恢复: L*k={c['Lk_product_3tier']} (真 {tr['k']*Lx}) | "
              f"L={c['L_3tier_recovered']}{ok(c['L_3tier_recovered_ok'])}(来自冷启动/二级) "
              f"k={c['k_3tier_recovered']}{ok(c['k_3tier_recovered_ok'])} "
              f"E={c['E_3tier_recovered']}{ok(c['E_3tier_recovered_ok'])}")


def _print_headline(results):
    print("\n################ HEADLINE  (2 级可识别部署, 多数票 /32) ################")
    n = len(results)

    def maj(key, field):
        g = (results[key]["summary"].get("2tier") or {})
        return g.get(field, 0) >= 16

    L = sum(maj(k, "L_exact") for k in results)
    K = sum(maj(k, "k_exact") for k in results)
    E = sum(maj(k, "E_lb_eq_E") for k in results)
    SH = sum(results[k]["summary"]["cross_deployment"]["shared_recovered_ok"] for k in results)
    print(f"精确 L: {L}/{n}   精确 k: {K}/{n}   精确 E: {E}/{n}   shared 正确: {SH}/{n}")
    print("\n逐模型 2 级 (L_exact/32, k_exact/32, pooled_period):")
    for key, c in results.items():
        t2 = c["summary"].get("2tier") or {}
        print(f"  {key:9} L* {c['L_compare_target']:<3} period={c['pooled_period']} | "
              f"L={t2.get('L_exact')}/{t2.get('n')} k={t2.get('k_exact')}/{t2.get('n')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="probe-only MoE architecture recovery")
    ap.add_argument("--output-tokens", type=int, default=12)
    args = ap.parse_args()
    run_all(args.output_tokens)
