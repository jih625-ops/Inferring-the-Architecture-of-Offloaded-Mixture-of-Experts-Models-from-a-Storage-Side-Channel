"""Attacker-only features and resampled time series from raw probe timestamps."""
from __future__ import annotations
import numpy as np


def _q(a, qs):
    return np.quantile(np.asarray(a, float), qs) if len(a) else np.zeros(len(qs))


def binned(t_ns, lat_us, *, start_ns=None, end_ns=None, width_ms=5.0):
    t = np.asarray(t_ns, float)
    v = np.asarray(lat_us, float)
    if not len(t):
        return np.zeros(1), np.zeros(1), np.zeros(1)
    start = float(t[0] if start_ns is None else start_ns)
    end = float(t[-1] + 1 if end_ns is None else end_ns)
    n = max(1, int(np.ceil((end - start) / (width_ms * 1e6))))
    keep = (t >= start) & (t < end)
    t, v = t[keep], v[keep]
    if not len(v):
        return np.zeros(n), np.zeros(n), np.zeros(n)
    ix = np.clip(((t - start) / (width_ms * 1e6)).astype(int), 0, n - 1)
    sums = np.bincount(ix, weights=v, minlength=n)
    counts = np.bincount(ix, minlength=n)
    med = float(np.median(v))
    means = np.divide(sums, counts, out=np.full(n, med), where=counts > 0)
    maxima = np.full(n, -np.inf)
    np.maximum.at(maxima, ix, v)
    maxima[counts == 0] = med
    return means, maxima, counts.astype(float)


def channel_features(t_ns, lat_us, *, n_bins=12, variant="raw"):
    t = np.asarray(t_ns, float)
    v = np.asarray(lat_us, float)
    if not len(v):
        return np.zeros(8 + 2 * n_bins)
    if variant == "normalized":
        baseline = np.median(v[t < t[0] + 15e6]) if np.any(t < t[0] + 15e6) else np.median(v)
        v = v / max(baseline, 1e-6)
    if variant == "smooth" and len(v) > 5:
        v = np.convolve(v, np.ones(5) / 5, mode="same")
    if variant == "truncate":
        cutoff = t[0] + 0.35e9
        keep = t <= cutoff
        t, v = t[keep], v[keep]
    stats = _q(v, [0.5, 0.9, 0.99])
    summary = [*stats, float(np.mean(v)), float(np.std(v)), float(len(v)),
               float(np.max(v)), float(np.mean(v > stats[0] * 1.5))]
    edges = np.linspace(t[0], t[-1] + 1, n_bins + 1)
    ix = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_bins - 1)
    local_mean = np.zeros(n_bins)
    local_max = np.zeros(n_bins)
    for j in range(n_bins):
        x = v[ix == j]
        local_mean[j] = float(np.mean(x)) if len(x) else stats[0]
        local_max[j] = float(np.max(x)) if len(x) else stats[0]
    return np.log1p(np.maximum(0, np.array([*summary, *local_mean, *local_max])))


def fuse_features(rec, channel="both", variant="raw"):
    p = channel_features(rec["pcie_t_ns"], rec["pcie_lat_us"], variant=variant)
    n = channel_features(rec["nvme_t_ns"], rec["nvme_lat_us"], variant=variant)
    if channel == "pcie":
        return p
    if channel == "nvme":
        return n
    if channel != "both":
        raise ValueError(channel)
    # Cross-channel coupling is summarized from 10 ms bins, up to 50 ms lag.
    start = max(rec["pcie_t_ns"][0], rec["nvme_t_ns"][0])
    end = min(rec["pcie_t_ns"][-1], rec["nvme_t_ns"][-1])
    x = binned(rec["pcie_t_ns"], rec["pcie_lat_us"], start_ns=start, end_ns=end, width_ms=10)[0]
    y = binned(rec["nvme_t_ns"], rec["nvme_lat_us"], start_ns=start, end_ns=end, width_ms=10)[0]
    m = min(len(x), len(y))
    x, y = x[:m], y[:m]
    cross = []
    for lag in range(-5, 6):
        a = x[max(0, lag):min(m, m + lag)]
        b = y[max(0, -lag):min(m, m - lag)]
        cross.append(float(np.corrcoef(a, b)[0, 1]) if len(a) > 3 and np.std(a) > 0 and np.std(b) > 0 else 0)
    return np.concatenate((p, n, np.nan_to_num(np.array(cross))))


def fine_features(rec, *, channel="both", start_ns=None, end_ns=None, width_ms=50.0,
                  n_bins=400):
    """Fine-grained, onset-aligned features for one (optionally cropped) trace.

    Each channel is resampled onto a short fixed grid from ``start_ns`` so that
    a single ~47 ms expert load is no longer averaged away.  Per bin we keep the
    mean and max latency and the probe count; whole-segment quantiles, an
    activity rate above a lead-derived threshold, and the inter-burst spacing
    distribution are appended.  ``start_ns`` should be the attacker-detected (or
    oracle) onset so that bins line up across prompts of different length.
    """
    out = []
    grids = {}
    for prefix in ("pcie", "nvme"):
        t = np.asarray(rec[f"{prefix}_t_ns"], float)
        v = np.asarray(rec[f"{prefix}_lat_us"], float)
        s = float(t[0] if start_ns is None else start_ns)
        e = float(t[-1] + 1 if end_ns is None else end_ns)
        means, maxima, counts = binned(t, v, start_ns=s, end_ns=e, width_ms=width_ms)
        means, maxima, counts = means[:n_bins], maxima[:n_bins], counts[:n_bins]
        pad = n_bins - len(means)
        if pad > 0:
            means = np.pad(means, (0, pad), constant_values=float(np.median(v)))
            maxima = np.pad(maxima, (0, pad), constant_values=float(np.median(v)))
            counts = np.pad(counts, (0, pad))
        grids[prefix] = np.log1p(np.maximum(0, means))
        lead = v[t < s] if np.any(t < s) else v[: max(5, len(v) // 20)]
        thr = max(np.quantile(lead, 0.95), np.median(lead) * 1.3) if len(lead) else np.median(v)
        active = v > thr
        gaps = np.diff(t[active]) / 1e6 if active.sum() > 1 else np.array([0.0])
        seg = v[(t >= s) & (t < e)]
        summary = [*np.log1p(np.quantile(seg if len(seg) else v, [0.5, 0.9, 0.99])),
                   float(np.mean(active)), float(active.sum()),
                   float(np.median(gaps)), float(np.std(gaps))]
        if channel in (prefix, "both"):
            out.append(np.concatenate((grids[prefix], np.log1p(np.maximum(0, maxima)),
                                       np.log1p(np.maximum(0, counts)), np.array(summary))))
    if channel == "both":
        m = min(len(grids["pcie"]), len(grids["nvme"]))
        x, y = grids["pcie"][:m], grids["nvme"][:m]
        cross = []
        for lag in range(-4, 5):
            a = x[max(0, lag):min(m, m + lag)]
            b = y[max(0, -lag):min(m, m - lag)]
            cross.append(float(np.corrcoef(a, b)[0, 1])
                         if len(a) > 3 and np.std(a) > 0 and np.std(b) > 0 else 0.0)
        out.append(np.nan_to_num(np.array(cross)))
    return np.concatenate(out)


def sequence(rec, *, channel="both", width_ms=5.0, n=130, normalize=False, start_ns=None):
    values = []
    for prefix in ("pcie", "nvme"):
        t = rec[f"{prefix}_t_ns"]
        v = rec[f"{prefix}_lat_us"]
        start = min(rec["pcie_t_ns"][0], rec["nvme_t_ns"][0]) if start_ns is None else start_ns
        means = binned(t, v, start_ns=start, end_ns=start + n * width_ms * 1e6,
                       width_ms=width_ms)[0][:n]
        if len(means) < n:
            means = np.pad(means, (0, n - len(means)), constant_values=np.median(means))
        means = np.log1p(np.maximum(0, means))
        if normalize:
            means = (means - np.median(means)) / max(np.std(means), 1e-6)
        values.append(means)
    if channel == "pcie":
        return values[0][None, :]
    if channel == "nvme":
        return values[1][None, :]
    return np.stack(values)


def detect_start(rec, *, threshold=3.0, width_ms=5.0, baseline_ms=150.0, min_run=4):
    """Earliest sustained latency rise across either channel.

    The baseline is estimated from the first ``baseline_ms`` of each channel,
    which must stay inside the victim-free probe lead; onsets are only accepted
    after that window.  A single elevated bin from scheduling jitter is ignored:
    the onset is the first bin starting a run of at least ``min_run`` consecutive
    elevated bins, so a longer, randomized lead does not cause early triggers.
    """
    start = min(rec["pcie_t_ns"][0], rec["nvme_t_ns"][0])
    end = max(rec["pcie_t_ns"][-1], rec["nvme_t_ns"][-1])
    guard = int(baseline_ms / width_ms)
    hits = []
    for prefix in ("pcie", "nvme"):
        means, maxima, _ = binned(rec[f"{prefix}_t_ns"], rec[f"{prefix}_lat_us"],
                                  start_ns=start, end_ns=end, width_ms=width_ms)
        baseline = means[:max(2, guard)]
        mid = np.median(baseline)
        mad = np.median(np.abs(baseline - mid)) + 1e-6
        elevated = (means > mid + threshold * mad) & (means > mid * 1.2)
        onset = None
        run = 0
        for i in range(guard, len(elevated)):
            run = run + 1 if elevated[i] else 0
            if run >= min_run:
                onset = i - min_run + 1
                break
        if onset is not None:
            hits.append(start + onset * width_ms * 1e6)
    return int(min(hits)) if hits else None
