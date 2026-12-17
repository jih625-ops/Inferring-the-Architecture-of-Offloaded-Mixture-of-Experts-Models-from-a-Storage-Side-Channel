#!/usr/bin/env python3
"""PCIe 探针的 Python 外壳：驱动编译好的 C++ 程序 windowed_probe。

分工：真正做计时的是 C++ 程序（windowed_probe.cu，循环不停做 H2D 拷贝并测延迟，采样率远高于
纯 Python）；这个文件只是“遥控器”——用子进程启动它，通过 stdin/stdout 的 JSON 协议发指令
（begin / end / close）、收数据，接口和 NVMe 探针一致（begin_window / end_window）。

安全边界：外壳只给 C++ 程序传不透明的窗口 ID，绝不传 prompt、标签、expert ID 或任何受害方记录。
所有特征都只来自攻击者自己那次 H2D 拷贝的完成延迟。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import select
import statistics
import subprocess
from typing import Any

DEFAULT_BINARY = Path(__file__).resolve().parent / "bin" / "windowed_probe"  # 编译产物路径


def _quantile(values: list[float], q: float) -> float:
    # 线性插值的分位数（不依赖 numpy），values 必须已排序。
    if not values:
        return math.nan
    index = (len(values) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def summarize(latencies: list[float], *, idle_threshold: float | None = None) -> dict[str, float]:
    """把一个窗口里所有 H2D 拷贝延迟（us）汇总成几个标量特征，全部只来自攻击者自己的延迟。

    中位/均值反映整体快慢，p99 这类尾延迟最能体现“被搬运争用时偶尔卡一下”，
    slow_fraction 则是超过阈值的采样占比。报告里图 3 的 p99 对比就来自这里。
    """
    features: dict[str, float] = {"probe_count": len(latencies)}
    ordered = sorted(float(x) for x in latencies)
    for key, q in (("median", 0.5), ("p90", 0.9), ("p99", 0.99)):
        features[f"host_us_{key}"] = _quantile(ordered, q)
    features["host_us_mean"] = statistics.fmean(ordered) if ordered else math.nan
    features["host_us_std"] = statistics.pstdev(ordered) if ordered else math.nan
    features["host_us_sum"] = float(sum(ordered))
    if idle_threshold is not None and ordered:
        features["slow_count"] = float(sum(1 for x in ordered if x > idle_threshold))
        features["slow_fraction"] = features["slow_count"] / len(ordered)
    return features


class CppProbe:
    """用子进程管理 windowed_probe，并通过 JSON 行协议控制它。接口对齐 NvmeProbe。"""

    def __init__(self, *, device: int = 0, probe_bytes: int = 65536, warmup: int = 50,
                 max_window_s: float = 30.0, timeout_s: float = 60.0, period_us: float = 0.0,
                 binary: str | Path = DEFAULT_BINARY) -> None:
        # probe_bytes=65536：每次 H2D 拷贝 64 KiB。period_us=0：不睡觉，尽可能高频采样。
        # warmup=50：正式采样前先做 50 次拷贝预热（建流、分配、让时钟稳定）。
        # max_window_s：单窗口上限，超时会被标记 capped 以防探针卡死。
        self.binary = Path(binary).resolve()
        if not self.binary.exists():
            raise FileNotFoundError(f"windowed_probe binary not found: {self.binary}")
        # 把配置拼成命令行参数传给 C++ 程序。
        self.args = ["--device", str(device), "--probe-bytes", str(probe_bytes),
                     "--warmup", str(warmup), "--max-window-s", str(max_window_s),
                     "--period-us", str(period_us)]
        self.timeout_s = float(timeout_s)
        self.probe_bytes = int(probe_bytes)
        self.process: subprocess.Popen[str] | None = None
        self.window_id: str | None = None
        self.context: dict[str, Any] = {}

    def __enter__(self) -> "CppProbe":
        return self.open()

    def open(self) -> "CppProbe":
        # 启动 C++ 子进程，stdin/stdout 接成管道，用文本行模式逐行收发 JSON。
        if self.process is not None:
            return self
        self.process = subprocess.Popen([str(self.binary), *self.args],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, bufsize=1)
        ready = self._receive()  # 等 C++ 预热完发回 ready
        if ready.get("event") != "ready":
            self.close()
            raise RuntimeError(f"Probe did not initialize: {ready}")
        self.context = ready  # 里面含 clock / probe_bytes 等元信息
        return self

    def _send(self, command: dict[str, Any]) -> None:
        # 往 C++ 的 stdin 写一行 JSON 指令。
        assert self.process and self.process.stdin
        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()

    def _receive(self) -> dict[str, Any]:
        # 读一行 C++ 返回的 JSON；用 select 加超时，防止 C++ 卡住时父进程无限等待。
        assert self.process and self.process.stdout
        if not select.select([self.process.stdout], [], [], self.timeout_s)[0]:
            raise TimeoutError("Probe did not respond")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Probe exited ({self.process.poll()})")
        message = json.loads(line)
        if message.get("event") == "error":
            raise RuntimeError(f"Probe error: {message.get('message')}")
        return message

    def begin_window(self, window_id: str) -> None:
        # 开窗：发 begin，C++ 从此开始不停拷贝并缓存延迟，直到收到 end。
        if self.window_id is not None:
            raise RuntimeError("End the current window first")
        self._send({"command": "begin", "window_id": str(window_id)})
        response = self._receive()
        if response.get("event") != "started":
            raise RuntimeError(f"Unexpected begin response: {response}")
        self.window_id = str(window_id)

    def end_window(self) -> dict[str, Any]:
        # 关窗：发 end，C++ 把这一窗的起始时刻 t_ns 和延迟 lat_us 作为一行 JSON 发回。
        if self.window_id is None:
            raise RuntimeError("No active window")
        self._send({"command": "end"})
        response = self._receive()
        if response.get("event") != "stopped":
            raise RuntimeError(f"Unexpected end response: {response}")
        self.window_id = None
        if response.get("capped"):  # 窗口超过 max_window_s，数据不可信，直接报错
            raise RuntimeError("Window exceeded max-window-s")
        return {"t_ns": response["t_ns"], "lat_us": response["lat_us"]}

    def close(self) -> None:
        # 优雅关闭：先发 close 让 C++ 自行退出；若超时或管道已断则 terminate/kill 兜底。
        process = self.process
        if process is None:
            return
        try:
            if process.poll() is None:
                self._send({"command": "close"})
                process.wait(timeout=5)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        finally:
            if process.stdin:
                process.stdin.close()
            if process.stdout:
                process.stdout.close()
            self.process = None
            self.window_id = None

    def __exit__(self, *_exc: Any) -> None:
        self.close()


if __name__ == "__main__":
    # 自测：开一个 50 ms 的空窗，打印采样数、估算采样率和中位延迟，用来确认探针能正常工作。
    import time
    with CppProbe() as probe:
        print("ready:", probe.context)
        probe.begin_window("selftest")
        time.sleep(0.05)
        window = probe.end_window()
        feats = summarize(window["lat_us"], idle_threshold=None)
        rate = len(window["lat_us"]) / 0.05
        print(f"samples={feats['probe_count']} rate~={rate:.0f}/s median={feats['host_us_median']:.2f}us")
