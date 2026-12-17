# build_artifacts — 从零重建权重并重新采集

`artifacts/` 下的外部大数据（权重 / expert_store / probe_file）导出时没带出来。本文件夹的脚本
**从零重建**它们，再把 trace 重新采集到 `build_artifacts/data/`（新文件夹，不覆盖原 `L**/E*/` 数据）。

## 选用模型
`TheBloke/Mixtral-8x7B-v0.1-AWQ`（group_size=128, 4-bit, zero_point）。单 expert 打包后
恰为 **91,521,024 字节**，与原项目一致。注：原项目若用 Instruct 版，加载时序特性相同（同维度/同量化），
仅生成文本不同，对"加载时序侧信道"研究无影响。

## 步骤
```bash
cd Expert_profiling
# 1) 下载权重 → artifacts/source_weights，整理 artifacts/source_metadata（~24 GB）
.venv/bin/python build_artifacts/01_download.py
# 2) 重打包 expert → artifacts/expert_store + expert_layout.json（~23 GB，校验 file_bytes=91521024）
.venv/bin/python build_artifacts/02_pack.py
# 3) 生成探针文件 artifacts/probe_file.bin（2 GiB，posix_fallocate 真实分配）
.venv/bin/python build_artifacts/03_make_probe_file.py
# 4) 自检：期望 Python/GPU/二进制/外部数据 全 [OK]
./setup_env.sh
# 5) 重新采集到新文件夹（不碰原数据）
.venv/bin/python src/collect_all_layers.py --out-root build_artifacts/data
#    冒烟： .venv/bin/python src/collect_all_layers.py --out-root build_artifacts/data --layers 0 15 31 --experts 0 1 --repeats 5
```

## 产物
```
artifacts/source_weights/      AWQ safetensors 分片 + index.json（runtime 读非 expert 权重）
artifacts/source_metadata/     config / tokenizer / index.json（小文件副本）
artifacts/expert_store/        layer_{L:02d}/expert_{e:02d}.bin（32×8）+ expert_layout.json
artifacts/probe_file.bin       NVMe 探针随机读的自有文件（2 GiB）
build_artifacts/data/L{LL}/E{e}/results/L{LL}_E{e}_traces.jsonl   ← 重新采集的 trace（按层组织，新数据）
```

## 磁盘
source_weights ~24G + expert_store ~23.4G + probe 2G ≈ 49G；重建前确认 `df -h` 有余量（当时 69G 可用）。

## 对齐保证（为什么 pack 不会错）
`02_pack.py` 写出的每个张量字节 + `expert_layout.json` 的 `{offset,nbytes,dtype,shape}`，与
`src/awq.py::packed_view` 的读法逐字段对齐；单 expert 9 个张量
（w1/w2/w3 × qweight/qzeros/scales，int32/int32/float16）按 4 字节对齐拼接，总长校验 = 91,521,024。
