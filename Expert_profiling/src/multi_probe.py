"""三探针封装：PCIe + NVMe + Staging Prime+Probe 同时套在一次推理外面。

扩展自 dual_probe.py，增加了 staging buffer 的 LLC Prime+Probe 通道。
三路探针在同一时间窗内并行采样，为多信道 per-expert profiling 提供数据。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from nvme_probe import NvmeProbe
from pcie_probe import CppProbe
from staging_probe import StagingProbeProcess


class MultiProbe:
    """三探针采集器：PCIe (H2D) + NVMe (SSD) + Staging (LLC Prime+Probe)。"""

    def __init__(self, probe_file: Path, staging_addr: int, staging_size: int, *,
                 pcie_bytes: int = 65536, pcie_period_us: float = 500,
                 nvme_bytes: int = 4096, nvme_period_us: float = 500,
                 staging_sample_sets: int = 64, staging_period_us: float = 100,
                 max_window_s: float = 300):
        self.pcie = CppProbe(probe_bytes=pcie_bytes, period_us=pcie_period_us,
                             max_window_s=max_window_s, timeout_s=max_window_s + 60)
        self.nvme = NvmeProbe(probe_file, block=nvme_bytes, period_us=nvme_period_us)
        self.staging = StagingProbeProcess(
            staging_addr, staging_size,
            sample_sets=staging_sample_sets, period_us=staging_period_us,
        )

    def __enter__(self):
        self.pcie.__enter__()
        try:
            self.nvme.__enter__()
        except Exception:
            self.pcie.__exit__(None, None, None)
            raise
        try:
            self.staging.__enter__()
        except Exception:
            self.nvme.__exit__(None, None, None)
            self.pcie.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        self.staging.__exit__(*exc)
        self.nvme.__exit__(*exc)
        self.pcie.__exit__(*exc)

    def run(self, ident: str, victim: Callable, *, lead_s: float = 0.1,
            tail_s: float = 0.1) -> tuple[dict, dict]:
        """一次完整的三通道采集。"""
        self.nvme.begin_window(ident)
        self.pcie.begin_window(ident)
        self.staging.begin_window(ident)
        try:
            time.sleep(lead_s)
            run = victim()
            time.sleep(tail_s)
        finally:
            staging = self.staging.end_window()
            pcie = self.pcie.end_window()
            nvme = self.nvme.end_window()
        attacker = {
            "id": ident,
            "pcie_t_ns": pcie["t_ns"], "pcie_lat_us": pcie["lat_us"],
            "nvme_t_ns": nvme["t_ns"], "nvme_lat_us": nvme["lat_us"],
            "staging_t_ns": staging["t_ns"], "staging_lat_us": staging["lat_us"],
        }
        return attacker, run


class DualProbeCompat:
    """兼容旧 DualProbe 接口：只用 PCIe + NVMe，不需要 staging 地址。"""

    def __init__(self, probe_file: Path, **kwargs):
        from dual_probe import DualProbe
        self._inner = DualProbe(probe_file, **kwargs)

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, *exc):
        self._inner.__exit__(*exc)

    def run(self, ident, victim, **kwargs):
        return self._inner.run(ident, victim, **kwargs)
