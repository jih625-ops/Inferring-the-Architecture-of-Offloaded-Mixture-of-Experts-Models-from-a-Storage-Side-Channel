#!/usr/bin/env python3
"""MoE 三级卸载的侧信道事件模拟器 + 缓存鲁棒恢复（exp0 的分类/恢复引擎 + 模拟器佐证）。

严格按真实 runtime get() 的三级 LRU 语义产生加载事件，事件字段与 `arch_rules` 一致，
故**真实冻结的 arch_rules.infer() 可直接吃模拟事件**做基线。两种部署拓扑：
  - 两级 SSD→GPU（host_cap=0）：每次 expert 调用都下盘，SSD 读流 = 完整计算流（1:1）。
  - 三级 SSD→DRAM→GPU（host_cap≥1）：缓存命中不下盘 → SSD 读漏；完整流在 H2D（缓存免疫）。

离线可跑（不需 GPU）。注意：这验证算法在忠实缓存模型下的行为；真·Mixtral 验证需 GPU。
"""
from __future__ import annotations
import sys
import random
from collections import OrderedDict, Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_rules as AR   # 同目录；冻结恢复规则

# ---- 设备/时序常数（ns） ----
BW = 91.5e6 / 1.0e6              # NVMe bytes/ms（routed 读≈1.0ms）
H2D_BW = 91.5e6 / 0.25e6        # H2D bytes/ms（更快，routed H2D≈0.25ms；时长仍∝字节）
ROUTED_BYTES = 91_521_024
SHARED_BYTES = int(ROUTED_BYTES * 1.97)
INTRA_GAP_NS = 20_000          # 层内相邻加载间隙
LAYER_GAP_NS = 400_000         # 跨层空闲（seg 据此切层）
TOKEN_GAP_NS = 1_500_000       # decode 步之间


def _nvme_dur(nbytes): return int(nbytes / BW * 1e6)
def _h2d_dur(nbytes):  return int(nbytes / H2D_BW * 1e6)


class LayerCache:
    """单层三级 LRU：gpu_entries / host_entries，语义同 mixtral_offload_runtime.get()。"""
    def __init__(self, gpu_cap, host_cap):
        self.gpu_cap, self.host_cap = gpu_cap, host_cap
        self.gpu: OrderedDict[int, None] = OrderedDict()
        self.host: OrderedDict[int, None] = OrderedDict()

    def access(self, e):
        if e in self.gpu:
            self.gpu.move_to_end(e); return "gpu"
        if e in self.host:
            self.host.move_to_end(e); src = "host"
        else:
            src = "nvme"
            if self.host_cap > 0:
                self.host[e] = None; self.host.move_to_end(e)
                while len(self.host) > self.host_cap: self.host.popitem(last=False)
        self.gpu[e] = None; self.gpu.move_to_end(e)
        while len(self.gpu) > self.gpu_cap: self.gpu.popitem(last=False)
        return src


def _make_router(L, E, seed, skew=1.3):
    rng = random.Random(seed)
    prefs = []
    for _ in range(L):
        w = [1.0 / ((i + 1) ** skew) for i in range(E)]
        rng.shuffle(w)
        w = np.array(w); prefs.append(w / w.sum())
    return prefs


def _route(pref, k, rng):
    idx = list(range(len(pref))); p = pref.copy(); chosen = []
    for _ in range(k):
        p = p / p.sum()
        c = rng.choices(idx, weights=p, k=1)[0]
        chosen.append(c); p[c] = 0
    return chosen


def simulate(L=32, E=8, k=2, gpu_cap=1, host_cap=0, shared=False,
             prompt_tokens=50, decode_tokens=16, seed=0, jitter=0.0):
    """返回 (events, prefill_end_ns, step_end_ns, truth)。事件字段同 arch_rules。"""
    rng = random.Random(seed)
    jrng = random.Random(seed * 7919 + 1)
    def jit(x): return max(1, int(x * (1.0 + jrng.gauss(0, jitter)))) if jitter else int(x)
    prefs = _make_router(L, E, seed)
    caches = [LayerCache(gpu_cap, host_cap) for _ in range(L)]
    events, step_end_ns, now = [], [], [1_000_000]

    def emit(layer, eid, nbytes):
        src = caches[layer].access(eid)
        now[0] += jit(INTRA_GAP_NS)
        if src == "gpu":
            return
        if src == "nvme":
            ns, ne = now[0], now[0] + jit(_nvme_dur(nbytes)); hs, he = ne, ne + jit(_h2d_dur(nbytes))
        else:
            ns = ne = None; hs, he = now[0], now[0] + jit(_h2d_dur(nbytes))
        events.append({"layer": layer, "expert_id": eid, "source": src,
                       "nvme_read_start_ns": ns, "nvme_read_end_ns": ne,
                       "h2d_start_ns": hs, "h2d_end_ns": he,
                       "load_start_ns": (ns if ns else hs), "ready_ns": he,
                       "nvme_bytes": nbytes if src == "nvme" else 0, "h2d_bytes": nbytes})
        now[0] = he

    def run_token(prefill_tok=1):
        for layer in range(L):
            now[0] += jit(LAYER_GAP_NS)
            used = set()
            for _ in range(prefill_tok):
                for eid in _route(prefs[layer], k, rng):
                    used.add(eid)
            order = list(used); rng.shuffle(order)
            for eid in order:
                emit(layer, eid, ROUTED_BYTES)
            if shared:
                emit(layer, E, SHARED_BYTES)

    run_token(prefill_tok=prompt_tokens)
    prefill_end_ns = now[0]
    for _ in range(decode_tokens):
        now[0] += jit(TOKEN_GAP_NS)
        run_token(prefill_tok=1)
        step_end_ns.append(now[0])

    truth = {"n_layers": L, "experts_per_layer": E, "topk": k, "gpu_cap": gpu_cap, "host_cap": host_cap}
    return events, prefill_end_ns, [prefill_end_ns] + step_end_ns, truth


# ----------------- 攻击者视角 -----------------
def view_nvme(events):
    """只看 SSD 读：丢掉命中缓存的事件（无 NVMe 读窗口）。两级部署下这就是完整流。"""
    return [e for e in events if e["source"] == "nvme"]


def view_h2d(events):
    """缓存免疫 H2D 视角：保留所有非 GPU 命中事件，H2D 窗口映射成 infer 的读窗口。"""
    out = []
    for e in events:
        if e["source"] == "gpu":
            continue
        out.append({**e, "nvme_read_start_ns": e["h2d_start_ns"], "nvme_read_end_ns": e["h2d_end_ns"]})
    return out


def _nvme_read_ns(e):
    return (e["nvme_read_end_ns"] - e["nvme_read_start_ns"]) if e["source"] == "nvme" else 0


# ----------------- 恢复方法 -----------------
def recover_baseline(events, pe, se):
    """两级规律①：直接数 SSD 读（真实冻结 infer()）。"""
    nv = view_nvme(events)
    if len(nv) < 10:
        return {"n_layers": None, "experts_per_layer": None, "topk": None}
    try:
        return AR.infer(nv, pe, BW * 1e6, step_end_ns=se)
    except Exception:
        return {"n_layers": None, "experts_per_layer": None, "topk": None}


def recover_h2d(events, pe, se):
    """只把 NVMe 换成 H2D 视角喂同一 infer()（缓存免疫但分段受隐形读干扰）。"""
    h2 = view_h2d(events)
    if len(h2) < 10:
        return {"n_layers": None, "experts_per_layer": None, "topk": None}
    try:
        return AR.infer(h2, pe, BW * 1e6, step_end_ns=se)
    except Exception:
        return {"n_layers": None, "experts_per_layer": None, "topk": None}


def recover_deconfound(events, pe, se):
    """三级规律②：H2D 完整计数 + 用 NVMe 通道减掉'磁盘读造成的假间隔'再分段。
    两路探针都无权限，攻击者可同时跑 → 可实现。"""
    ev = sorted([e for e in events if e["source"] != "gpu"], key=lambda e: e["h2d_start_ns"])
    if len(ev) < 10:
        return {"n_layers": None, "experts_per_layer": None, "topk": None}

    def gaps_of(seq):
        return np.array([max((seq[i]["h2d_start_ns"] - seq[i-1]["h2d_end_ns"]) - _nvme_read_ns(seq[i]), 1_000)
                         for i in range(1, len(seq))])

    def seg(seq):
        if len(seq) < 2:
            return [seq]
        g = gaps_of(seq); cap = np.percentile(g, 98)
        thr = float(np.exp(AR.otsu(np.log(np.clip(g[g <= cap], 1e-3, None)))))
        blocks, cur = [], [seq[0]]
        for i in range(1, len(seq)):
            (blocks.append(cur), cur := [seq[i]]) if g[i-1] > thr else cur.append(seq[i])
        blocks.append(cur); return blocks

    pref = [e for e in ev if e["h2d_start_ns"] < pe]
    dec = [e for e in ev if e["h2d_start_ns"] >= pe]
    topk = Counter([len(b) for b in seg(dec)]).most_common(1)[0][0] if len(dec) > 5 else None
    n_layers = None
    if se and len(se) >= 2 and topk:
        counts = []
        for i in range(1, len(se)):
            segd = [e for e in dec if se[i-1] <= e["h2d_start_ns"] < se[i]]
            if len(segd) > topk:
                counts.append(len(seg(segd)))
        if counts:
            n_layers = int(np.median(counts))
    if n_layers is None:
        n_layers = len(seg(pref))
    experts_per_layer = round(len(pref) / n_layers) if n_layers else None
    return {"n_layers": n_layers, "experts_per_layer": experts_per_layer, "topk": topk}


def recover_countL(events, pe, se):
    """改进(来自第一步 exp02 规律③)：L 用**计数恒等式**替代时序分段。
    冷 prefill 每层恰好加载其激活的 distinct experts 各一次 → 每层 prefill load 计数 = E，
    总 prefill load = L×E → **L = round(prefill载入计数 / E)**。纯计数 → 抖动+缓存双免疫。
    E 用 prefill 分块的**块大小众数**（= 每层 load 数，无需身份）；top-k 同去混杂。"""
    ev = sorted([e for e in events if e["source"] != "gpu"], key=lambda e: e["h2d_start_ns"])
    if len(ev) < 10:
        return {"n_layers": None, "experts_per_layer": None, "topk": None}

    def gaps_of(seq):
        return np.array([max((seq[i]["h2d_start_ns"] - seq[i-1]["h2d_end_ns"]) - _nvme_read_ns(seq[i]), 1_000)
                         for i in range(1, len(seq))])

    def seg(seq):
        if len(seq) < 2:
            return [seq]
        g = gaps_of(seq); cap = np.percentile(g, 98)
        thr = float(np.exp(AR.otsu(np.log(np.clip(g[g <= cap], 1e-3, None)))))
        blocks, cur = [], [seq[0]]
        for i in range(1, len(seq)):
            (blocks.append(cur), cur := [seq[i]]) if g[i-1] > thr else cur.append(seq[i])
        blocks.append(cur); return blocks

    pref = [e for e in ev if e["h2d_start_ns"] < pe]
    dec = [e for e in ev if e["h2d_start_ns"] >= pe]
    topk = Counter([len(b) for b in seg(dec)]).most_common(1)[0][0] if len(dec) > 5 else None
    psizes = [len(b) for b in seg(pref) if b]                       # 块大小 = 每层 load 数（无身份）
    E = Counter(psizes).most_common(1)[0][0] if psizes else None
    n_layers = round(len(pref) / E) if E else None                 # 计数恒等式定 L
    return {"n_layers": n_layers, "experts_per_layer": E, "topk": topk}


def recover_autocorr(events, pe, se):
    """三级规律②（缓存鲁棒，真·Mixtral 已验证）：H2D 计数 + **自相关周期**定 k。
    每个 decode 步每层恰 k 个 H2D → 间隔序列周期 = k；缓存只改间隔**时长**不改**周期**，
    故周期对缓存免疫（阈值分段在缓存下崩，周期不崩）。
      k = 间隔自相关的**首个正局部峰**（period-k 在所有 k 倍数 lag 都为正，不能用 argmax）；
      P = 每 decode 步 H2D 数中位（=L×k，缓存免疫）→ L = round(P/k)；
      E = round(prefill H2D 数 / L)（prefill 总数亦缓存免疫）。
    残留 L off-by-1 来自 GPU 常驻 expert（唯一盲点）。"""
    ev = sorted([e for e in events if e["source"] != "gpu"], key=lambda e: e["h2d_start_ns"])
    if len(ev) < 10:
        return {"n_layers": None, "experts_per_layer": None, "topk": None}
    pref = [e for e in ev if e["h2d_start_ns"] < pe]
    seqs, D_per_step = [], []
    if se and len(se) >= 2:
        for i in range(1, len(se)):
            s = [e for e in ev if se[i-1] <= e["h2d_start_ns"] < se[i]]
            D_per_step.append(len(s))
            if len(s) >= 8:
                seqs.append(np.array([s[j]["h2d_start_ns"] - s[j-1]["h2d_end_ns"]
                                      for j in range(1, len(s))], float))
    if not seqs or not D_per_step:
        return {"n_layers": None, "experts_per_layer": None, "topk": None}

    def autocorr(lag):
        vals = []
        for g in seqs:
            if len(g) > lag and g.std() > 0:
                z = (g - g.mean()) / g.std()
                vals.append(float(np.mean(z[:-lag] * z[lag:])))
        return float(np.mean(vals)) if vals else 0.0

    ac = {lag: autocorr(lag) for lag in range(1, 10)}
    k = None
    for lag in range(2, 9):                       # 首个正局部峰（非 argmax）
        if ac[lag] > 0.03 and ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1]:
            k = lag; break
    if k is None and ac[1] > 0.03:                # 无交替 → 每层单事件（top-1）
        k = 1
    P = float(np.median(D_per_step))              # L×k，缓存免疫
    n_layers = round(P / k) if (P and k) else None
    E = round(len(pref) / n_layers) if n_layers else None
    return {"n_layers": n_layers, "experts_per_layer": E, "topk": k}


# ----------------- 统一恢复：先分类，再路由 -----------------
def classify_regime(events, thresh=0.03):
    """先分清部署类别（规律路由的前置判据）。只数两类事件、零时序：
      两级 SSD→计算单元：每次非 GPU 常驻加载都下盘 → NVMe 数 == H2D 数（DRAM 命中比≈0）。
      三级 SSD→DRAM→计算单元：命中 DRAM 不下盘 → NVMe 数 < H2D 数（命中比 >0，越热越大）。
    判据 dram_hit_fraction = 1 − n_nvme/n_h2d；> thresh 判三级，否则两级。
    注：三级但缓存全冷时命中比=0，会判两级——此时规律①本就成立，路由仍正确。"""
    nongpu = [e for e in events if e["source"] != "gpu"]
    n_h2d = len(nongpu)
    n_nvme = sum(1 for e in nongpu if e["source"] == "nvme")
    frac = (1.0 - n_nvme / n_h2d) if n_h2d else 0.0
    return {"regime": "3tier" if frac > thresh else "2tier",
            "dram_hit_fraction": frac, "n_h2d": n_h2d, "n_nvme": n_nvme}


def recover_auto(events, pe, se):
    """统一架构恢复：classify_regime 先分类 → 路由到对应规律。
      2tier → 规律①：SSD 读流=完整计算流，直接数 NVMe（recover_baseline）。
      3tier → 规律②：H2D 缓存免疫计数 + 自相关周期（recover_autocorr）。"""
    c = classify_regime(events)
    if c["regime"] == "2tier":
        r = recover_baseline(events, pe, se)
        rule = "① SSD=完整计算流(数 NVMe)"
    else:
        r = recover_autocorr(events, pe, se)
        rule = "② H2D 免疫+自相关周期"
    return {"n_layers": r.get("n_layers"), "experts_per_layer": r.get("experts_per_layer"),
            "topk": r.get("topk"), "regime": c["regime"],
            "dram_hit_fraction": round(c["dram_hit_fraction"], 3), "rule": rule}


# ----------------- 评测 -----------------
def exact(r, L, E, k):
    return r.get("n_layers") == L and r.get("experts_per_layer") == E and r.get("topk") == k


def success_rate(method, L, E, k, host_cap, seeds=20, jitter=0.15, **kw):
    hit = 0
    for sd in range(seeds):
        events, pe, se, _ = simulate(L=L, E=E, k=k, host_cap=host_cap, seed=sd, jitter=jitter, **kw)
        hit += exact(method(events, pe, se), L, E, k)
    return 100.0 * hit / seeds
