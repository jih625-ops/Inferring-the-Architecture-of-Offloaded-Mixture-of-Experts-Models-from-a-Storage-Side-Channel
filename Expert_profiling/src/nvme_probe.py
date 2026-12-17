#!/usr/bin/env python3
"""NVMe 探针：一个独立进程，用 O_DIRECT、队列深度 1（QD1）去读它自己的文件，测量每次读取的延迟。

原理：攻击者进程和受害方（Mixtral 推理）共用同一块 SSD。当受害方因 expert 缺失而从
NVMe 搬权重时，会占用 SSD 带宽与控制器队列，这个探针自己的小块随机读就会变慢。因此延迟
的抬升就间接反映出“此刻 SSD 上有人在搬数据”——探针只看自己的读延迟，从不接触受害方的任何
数据（prompt、标签、权重内容都读不到），这正是“无特权旁观者”威胁模型的体现。

O_DIRECT：绕过操作系统页缓存，每次读都真正下到 SSD，否则命中缓存会让延迟失真。
QD1：每次只发一个读请求、等它返回再发下一个，这样测到的是单请求的真实往返延迟。
"""
from __future__ import annotations
import mmap
import multiprocessing as mp
import os
import random
import time
from pathlib import Path


def _worker(conn, path: str, block: int, period_us: float, seed: int):
    # 在独立子进程里运行的采样循环。conn 是与父进程通信的管道，只传测量指令，不传任何受害方信息。
    # O_DIRECT 打开自己的探针文件：绕过页缓存，保证每次读都真正落到 SSD。
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    # O_DIRECT 要求缓冲区按页对齐，用匿名 mmap 分配一块 block 字节的对齐内存接收数据。
    buf = mmap.mmap(-1, block)
    view = memoryview(buf)
    # 文件里一共有多少个 block，用于后面随机挑一个偏移去读。
    nblocks = os.stat(path).st_size // block
    # 固定种子的随机数发生器：随机偏移避免 SSD/控制器对顺序读做预取，保证每次都是“冷”随机读；
    # 固定种子让不同运行的偏移序列可复现。
    rng = random.Random(seed)
    # 握手：告诉父进程已就绪，并报告用的时钟（perf_counter_ns）、块大小和采样间隔。
    conn.send({"event": "ready", "clock": "perf_counter_ns", "block": block,
               "period_us": period_us})
    try:
        while True:
            command = conn.recv()
            if command["cmd"] == "close":  # 收到关闭指令则退出进程
                break
            if command["cmd"] != "begin":  # 正常协议下只应收到 begin
                raise ValueError(command)
            # 一个测量窗口开始：starts 存每次读的起始时刻（ns），latencies 存每次读的延迟（us）。
            starts, latencies = [], []
            ident = command["id"]  # 不透明的窗口 ID，仅用于把这段数据和某次推理对上号
            conn.send({"event": "started", "id": ident})
            while True:
                # 非阻塞地看父进程有没有发来 end；没有就继续采样，不让检查拖慢采样循环。
                if conn.poll():
                    msg = conn.recv()
                    if msg["cmd"] == "end":
                        break
                # 随机挑一个 block 对齐的偏移去读。
                offset = rng.randrange(nblocks) * block
                t0 = time.perf_counter_ns()          # 读之前打时间戳
                n = os.preadv(fd, [view], offset)     # QD1：发一个读、同步等它完成
                t1 = time.perf_counter_ns()           # 读之后打时间戳
                if n != block:                        # O_DIRECT 下短读属于异常，直接报错
                    raise RuntimeError(f"O_DIRECT short read {n}/{block}")
                starts.append(t0)
                latencies.append((t1 - t0) / 1000)    # ns 转 us 存起来
                if period_us:                         # 可选的采样间隔：留出空隙降低探针自身负载
                    time.sleep(period_us / 1e6)
            # 窗口结束，把这一窗所有时间戳和延迟一次性发回父进程。
            conn.send({"event": "stopped", "id": ident, "t_ns": starts, "lat_us": latencies})
    finally:
        # 无论如何都释放缓冲区、关闭文件描述符。
        view.release()
        buf.close()
        os.close(fd)


class NvmeProbe:
    """父进程这边的句柄：负责启动/关闭采样子进程，并用 begin_window / end_window 控制一次测量。"""

    def __init__(self, path: str | Path, *, block: int = 4096, period_us: float = 200,
                 seed: int = 20261005):
        # block=4096：每次读 4 KiB（一个页），足够小，能敏感地感知带宽争用。
        # period_us=200：两次采样之间的间隔（微秒）。实际主实验里由 DualProbe 改成 500。
        self.path = str(path)
        self.block = block
        self.period_us = period_us
        self.seed = seed
        self.process = None
        self.conn = None

    def __enter__(self):
        # 用 spawn 方式起一个干净的子进程（不继承父进程状态），父子之间用 Pipe 通信。
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        self.process = ctx.Process(target=_worker,
                                   args=(child, self.path, self.block, self.period_us, self.seed))
        self.process.start()
        child.close()          # 父进程保留 parent 端，关掉 child 端
        self.conn = parent
        ready = parent.recv()  # 等子进程发回 ready 握手
        if ready.get("event") != "ready":
            raise RuntimeError(ready)
        return self

    def begin_window(self, ident: str):
        # 开始一个测量窗口：通知子进程从现在起持续采样，直到 end_window。
        self.conn.send({"cmd": "begin", "id": ident})
        msg = self.conn.recv()
        if msg.get("event") != "started":
            raise RuntimeError(msg)

    def end_window(self):
        # 结束窗口：子进程把这一窗的全部时间戳 t_ns 和延迟 lat_us 一次性返回。
        self.conn.send({"cmd": "end"})
        msg = self.conn.recv()
        if msg.get("event") != "stopped":
            raise RuntimeError(msg)
        return msg

    def __exit__(self, *_):
        # 退出时让子进程关闭；若 5 秒内没退则强制终止，避免残留进程。
        if self.conn:
            self.conn.send({"cmd": "close"})
            self.conn.close()
        if self.process:
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()

