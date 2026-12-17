# Expert_profiling — 运行手册（采集 + 分析）

单模型（Mixtral）per-expert 白盒 profiling：采集每个 (layer,expert) 的冷加载时序 + 4 信道探针，
再做两支白盒分析：**01 冷加载域**（信号定性 + 机制，核心：NVMe 探针 = 加载速度代理）、
**02 缓存部署域**（三路信道签名：H2D 计数免疫 / NVMe 只数 cold miss / GPU 常驻盲点）。
（架构恢复在缓存下的稳健性、跨模型验证属第二步，见 `../Transfer eva/common/run_model_both.py`。）

## 环境
- venv：`./.venv`（软链 → ../Moe_off/.venv）；依赖见 `requirements.txt`
- 需要：目标 NVMe 上的 `artifacts/`（expert_store + probe_file.bin）、一块 CUDA GPU
- 所有命令在项目根 `Expert_profiling/` 下执行

## 目录约定
```
src/                     采集与探针：mixtral_runtime / nvme_probe / pcie_probe / staging_probe
                         / multi_probe / collect_single_expert / collect_all_layers
L{LL}/E{e}/results/      原始数据：按层组织（每层 8 个 E* 子目录），各一个 L{LL}_E{e}_traces.jsonl
experiments/NN_name/     一个分析实验 = NOTES.md + src/ + results/ + figures/
template/                采集(+分析)骨架：collect_template.py / analysis_template.py / NOTES_template.md
summary/                 汇总统计与报告 PDF
FINDINGS.md              全 32 层核心发现（主文档）
```

## 1) 采集
```bash
# 全量：32 层 × 8 expert × 20 repeat，一次批量（~36 min，跨层同条件）
.venv/bin/python src/collect_all_layers.py
# 子集冒烟
.venv/bin/python src/collect_all_layers.py --layers 0 15 31 --experts 0 1 --repeats 5
```
自定义采集也可从模板起：`.venv/bin/python template/collect_template.py --layers 0 15 31`

## 2) 分析（白盒实验）
```bash
# 01 冷加载域：信号定性 + 机制（物理本质=加载速度代理 / 冷加载→NVMe 信道 / 放置决定快慢）
.venv/bin/python experiments/01_whitebox_profiling/src/whitebox_profiling.py

# 02 缓存部署域：三路信道签名（H2D 计数免疫 / NVMe 只数 cold miss / GPU 常驻盲点）
#    纯读自带 JSON，不需 GPU/权重
.venv/bin/python experiments/02_cache_regime_profiling/src/cache_regime_profile.py
```
> 假设、判据、结果表见各实验 `NOTES.md`；流程总览见根目录 [EXPERIMENTS.md](../EXPERIMENTS.md)。
> **架构恢复**在缓存下是否存活、PCIe+SSD 合并反制、跨模型验证属第二步，见 `../Transfer eva/common/run_model_both.py`。

## 权限 / 威胁模型（重要）
- 探针是用户态进程、`O_DIRECT` + QD1 读**自己的文件** → **不需要 root**，读不到受害方任何数据
- `drop_caches`（可选）需 root，默认**不用**（expert 读为 O_DIRECT 且总量 ≫ SSD 缓存，影响很小）
- 本项目的加载时序取自 runtime instrumentation（白盒可观测）；已验证无权限 NVMe 探针可重建该时序（|r|≈0.9）
