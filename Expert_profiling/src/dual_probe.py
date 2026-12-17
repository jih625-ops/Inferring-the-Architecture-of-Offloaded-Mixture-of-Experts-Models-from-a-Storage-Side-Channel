"""双探针封装：把 PCIe 探针和 NVMe 探针同时套在一次推理（victim）外面。

这是采集脚本直接用的入口。它同时开两条通道——PCIe（H2D 拷贝延迟）和 NVMe（SSD 读延迟）——
在一个时间窗内并行采样，窗口中间触发一次受害方推理，最后把两路原始时间序列一起返回。
两条通道对应权重搬运的两段路径：NVMe 读（主副本从 SSD 读到 staging）和 H2D 拷贝（staging 搬进 GPU）。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from nvme_probe import NvmeProbe
from pcie_probe import CppProbe


class DualProbe:
    def __init__(self, probe_file: Path, *, pcie_bytes: int = 65536,
                 pcie_period_us: float = 500, nvme_bytes: int = 4096,
                 nvme_period_us: float = 500, max_window_s: float = 300):
        # 主实验的实际配置：PCIe 每次拷 64 KiB、NVMe 每次读 4 KiB，两路采样间隔都是 500 us。
        # 这些值记录在 ab_sessions/text_type_v2/protocol.json 里。
        # PCIe 探针的 timeout 比 max_window_s 多留 60 s 余量，避免正常收尾被误判为超时。
        self.pcie = CppProbe(probe_bytes=pcie_bytes, period_us=pcie_period_us,
                             max_window_s=max_window_s, timeout_s=max_window_s + 60)
        self.nvme = NvmeProbe(probe_file, block=nvme_bytes, period_us=nvme_period_us)

    def __enter__(self):
        # 先起 PCIe 探针；若 NVMe 探针起失败，回滚关掉已起的 PCIe，避免残留子进程。
        self.pcie.__enter__()
        try:
            self.nvme.__enter__()
        except Exception:
            self.pcie.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        # 两个探针都关掉。
        self.nvme.__exit__(*exc)
        self.pcie.__exit__(*exc)

    def run(self, ident: str, victim: Callable, *, lead_s: float = 0.1,
            tail_s: float = 0.1) -> tuple[dict, dict]:
        # 一次完整采集：ident 是这次的窗口 ID，victim 是跑一次推理的回调。
        # 两路探针先开窗开始采样。
        self.nvme.begin_window(ident)
        self.pcie.begin_window(ident)
        try:
            time.sleep(lead_s)   # 前导：推理开始前先空采一段，作为“无搬运”基线，也供起点检测估基线
            run = victim()       # 触发一次受害方推理（探针在此期间持续采样）
            time.sleep(tail_s)   # 结尾：推理结束后再采一小段，确保收尾的搬运也被记录
        finally:
            # 无论推理是否异常，都要关窗取回数据。
            pcie = self.pcie.end_window()
            nvme = self.nvme.end_window()
        # 攻击者侧记录：两路各自的起始时刻（t_ns）与延迟（lat_us）。只有这些会进 attacker_traces.jsonl。
        attacker = {"id": ident, "pcie_t_ns": pcie["t_ns"],
                    "pcie_lat_us": pcie["lat_us"],
                    "nvme_t_ns": nvme["t_ns"],
                    "nvme_lat_us": nvme["lat_us"]}
        # run 是受害方自己的真值（路由、加载事件、时长等），和攻击者轨迹分开保存，只用于离线评分。
        return attacker, run
