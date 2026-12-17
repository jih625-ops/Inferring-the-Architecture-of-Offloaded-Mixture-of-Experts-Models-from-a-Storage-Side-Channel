#!/usr/bin/env python3
"""MoE 架构侧信道推断规律（模型无关）。exp1(Mixtral) 与 exp2(Qwen) 共用同一份代码盲推断。

输入：真实推理的加载事件（每次加载的 NVMe 读窗口/H2D 窗口），prefill/step 边界，设备带宽。
输出：架构估计（层数、每层 expert 数、top-k、expert 大小、是否有 shared expert、拓扑）。
推断只用时序 + 设备带宽（带宽是目标盘的物理属性，攻击者可独立基准测得），不用任何标签。

规律 R1..R7 见各实验 NOTES。关键做法：
  - Otsu 二分阈值（参数无关）：既分"层内 vs 跨层"的空闲间隔（切层），也分"小 vs 大"的加载时长
    （routed vs shared expert）。
"""
from __future__ import annotations
from collections import Counter
import numpy as np


def otsu(values: np.ndarray) -> float:
    """Otsu 二分阈值：最大化类间方差，把一维值分成两簇。参数无关。"""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float(v.max()) if len(v) else 0.0
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-9:
        return float(hi)
    hist, edges = np.histogram(v, bins=64)
    centers = (edges[:-1] + edges[1:]) / 2
    tot = hist.sum()
    w0 = np.cumsum(hist); w1 = tot - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    msum = (hist * centers).sum()
    m1 = (msum - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    k = int(np.argmax(between[:-1]))
    return float(centers[k])


def _t(e):
    return e["nvme_read_start_ns"] or e["load_start_ns"]


def nvme_ms(e):
    return (e["nvme_read_end_ns"] - e["nvme_read_start_ns"]) / 1e6


def seg_layers(events):
    """按'上一次 ready → 下一次 nvme_read_start'的空闲间隔做 Otsu 分块（跨层间隔更大）。
    返回块列表（每块 = 一层的加载事件）。

    稳健性：层内/跨层间隔比值因模型而异（Mixtral ~1.5, Qwen ~8），且 prefill 偶有巨大离群间隔
    （冷启动/GC）。故裁掉 top 2% 离群后在 log 空间做 Otsu（压缩动态范围，两模型通用）。"""
    ev = sorted(events, key=_t)
    gaps = np.array([(_t(ev[i]) - (ev[i-1]["ready_ns"] or ev[i-1]["h2d_end_ns"])) / 1e6
                     for i in range(1, len(ev))])
    g = gaps[gaps > 0]
    cap = np.percentile(g, 98) if len(g) else 0
    core = np.log(np.clip(g[g <= cap], 1e-3, None))
    thr = float(np.exp(otsu(core)))
    blocks, cur = [], [ev[0]]
    for i in range(1, len(ev)):
        (blocks.append(cur), cur := [ev[i]]) if gaps[i-1] > thr else cur.append(ev[i])
    blocks.append(cur)
    return blocks, thr


def classify_sizes(events):
    """按 NVMe 读时长 Otsu 二分出'小/大'两类 expert。返回 (is_bimodal, small_ms, large_ms, thr)。"""
    d = np.array([nvme_ms(e) for e in events])
    thr = otsu(d)
    small, large = d[d <= thr], d[d > thr]
    # 双峰判定：两簇都非空且中位比 > 1.6（shared expert 最小为 routed 的 2×，测得 ~1.97；
    # 均匀大小的模型 Otsu 强分后比值 ~1.1-1.3，不会误判）
    bimodal = len(large) > 0 and len(small) > 0 and (np.median(large) / np.median(small) > 1.6)
    return bimodal, float(np.median(small)), (float(np.median(large)) if len(large) else None), thr


def infer(events, prefill_end_ns, bandwidth_bytes_per_ms, step_end_ns=None):
    """从加载事件盲推断架构。step_end_ns：各生成步结束时刻（token 发射时间，可观测），
    用于无 shared 模型时按 decode 步分段数层。"""
    ev = sorted(events, key=_t)
    pref = [e for e in ev if _t(e) < prefill_end_ns]
    dec = [e for e in ev if _t(e) >= prefill_end_ns]

    # R1 拓扑：每次加载 nvme 读窗口在 h2d 窗口之前
    seq = np.mean([e["nvme_read_start_ns"] <= e["h2d_start_ns"] for e in ev
                   if e["nvme_read_start_ns"] and e["h2d_start_ns"]])
    topo = "NVMe->host->GPU (3-tier)" if seq > 0.95 else "unclear"

    # R2/R3 大小 & 是否有 shared（第二个更大的 size 模）
    bimodal, small_ms, large_ms, size_thr = classify_sizes(ev)
    routed_bytes = small_ms * bandwidth_bytes_per_ms
    shared_bytes = large_ms * bandwidth_bytes_per_ms if (bimodal and large_ms) else None

    def is_small(e):
        return (not bimodal) or nvme_ms(e) <= size_thr

    def split_by_beacon(seq):
        """按'大尺寸(shared)加载'做层定界符：每层以一个大加载收尾。返回各块的 routed(小)加载数。"""
        blocks, cur = [], 0
        for e in seq:
            if is_small(e):
                cur += 1
            else:
                blocks.append(cur); cur = 0
        return blocks

    if bimodal:
        # R4 层数 = prefill 内 shared(大)加载数（always-on 共享 expert 每层加载一次，是 per-layer 信标）
        prefill_routed = split_by_beacon(pref)       # 每元素 = 该层 routed 加载数
        n_layers = len(prefill_routed)
        experts_per_layer = max(prefill_routed) if prefill_routed else None  # 跨 token 饱和到池大小
        # R6 top-k = decode 每层(相邻 shared 之间)的 routed 加载数众数
        dec_routed = [c for c in split_by_beacon(dec) if c > 0]
        topk = Counter(dec_routed).most_common(1)[0][0] if dec_routed else None
        has_shared = True
        gap_thr = None
    else:
        # 无 shared：prefill 每层加载全部 expert(占比低→分块不可靠)；改用 decode 数层
        # （decode 每层只加载 top-k 个，占比高→分块可靠）。
        has_shared = False
        gap_thr = None
        # top-k：decode 分块大小众数
        topk = None
        if len(dec) > 5:
            dblocks, _ = seg_layers(dec)
            sizes = [len(b) for b in dblocks]
            topk = Counter(sizes).most_common(1)[0][0] if sizes else None
        # n_layers：按 decode 步切分，每步内 seg_layers 的块数 = 层数，取众数
        n_layers = None
        if step_end_ns and len(step_end_ns) >= 2:
            bounds = list(step_end_ns)           # bounds[0]=prefill_end
            counts = []
            for i in range(1, len(bounds)):
                seg = [e for e in dec if bounds[i-1] <= _t(e) < bounds[i]]
                if len(seg) > topk:
                    counts.append(len(seg_layers(seg)[0]))
            if counts:
                n_layers = int(np.median(counts))
        if n_layers is None:                     # 退路：仍用 prefill 分块
            n_layers = len(seg_layers(pref)[0])
        # experts/layer：prefill 加载总数 / 层数（prefill 每层加载全部激活 expert）
        experts_per_layer = round(len(pref) / n_layers) if n_layers else None

    return {
        "topology": topo,
        "n_layers": n_layers,
        "experts_per_layer": experts_per_layer,
        "topk": topk,
        "routed_expert_bytes": float(routed_bytes),
        "shared_expert_bytes": shared_bytes,
        "has_shared_expert": bool(has_shared),
        "two_expert_sizes": bool(bimodal),
        "routed_nvme_ms": small_ms,
        "shared_nvme_ms": large_ms,
        "gap_threshold_ms": gap_thr,
        "size_threshold_ms": size_thr,
        "n_prefill_loads": len(pref),
    }


def derive_ffn(expert_bytes, n_matrices=3, bit_width=16, meta_overhead=0.0):
    """由 expert 字节 + '3 矩阵(gate/up/down)' + 位宽先验，给定 hidden 反解 FFN 维度。"""
    out = {}
    for hidden in (2048, 4096, 6144, 8192):
        ffn = expert_bytes / (n_matrices * hidden * (bit_width / 8) * (1 + meta_overhead))
        out[hidden] = round(ffn)
    return out
