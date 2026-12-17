#!/usr/bin/env python3
"""重建·第3步：生成 NVMe 探针要随机读的自有文件 artifacts/probe_file.bin。

探针用 O_DIRECT + QD1 随机读这个文件来感知 SSD 带宽竞争。用 posix_fallocate 真实分配磁盘块
（非稀疏空洞，否则 O_DIRECT 读不到真实 SSD 活动）。2 GiB 足够随机偏移且不被缓存吃掉。

用法： .venv/bin/python build_artifacts/03_make_probe_file.py
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "artifacts" / "probe_file.bin"
SIZE = 2 * 1024 * 1024 * 1024   # 2 GiB

def main():
    PROBE.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(PROBE), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        os.posix_fallocate(fd, 0, SIZE)     # 真实分配磁盘块
    finally:
        os.close(fd)
    print(f"DONE  {PROBE}  ({SIZE} bytes, {os.stat(PROBE).st_size} on disk)")

if __name__ == "__main__":
    main()
