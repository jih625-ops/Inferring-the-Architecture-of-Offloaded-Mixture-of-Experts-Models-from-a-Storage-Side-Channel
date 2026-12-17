# 项目总览 / 结构索引 —— MoE 专家加载侧信道

> 一句话：在**已知**模型上刻画 MoE 专家"怎么被加载"的侧信道规律，再把规律**冻结**、
> 仅凭侧信道**盲推断未见模型的架构**（层数 / 每层专家数 / top-k / 专家大小 / 有无 shared / 卸载拓扑）。

## 两步 pipeline（两个文件夹 = 一个整体）
```text
第一步  Expert_profiling/              第二步  Transfer eva/
已知模型(Mixtral) 白盒观测      ──►     把规律冻结进 common/arch_rules.py，
每个 expert 怎么加载、信道规律           对未见模型仅凭侧信道盲推断架构，并做两种部署验证
  └─ 产出：可迁移的加载规律 ────────────┘
```
`Transfer eva/common/` 通过软链复用第一步的 `.venv`、Mixtral runtime/探针、artifacts。

## 从哪看起
| 想了解 | 看这里 |
|---|---|
| 全项目总报告（PDF + 源 md） | `../Transfer eva/总报告/`（`总报告.pdf` / `总报告.md`，单独文件夹，跨两步） |
| 第一步整体 + 当前堵点 | [README.md](README.md) |
| 第一步核心发现（全 32 层、缓存域规律） | [FINDINGS.md](FINDINGS.md) |
| 第一步实验怎么实现/串起来 | [EXPERIMENTS.md](EXPERIMENTS.md) |
| 跑起来 / 新机器恢复环境 | [SETUP.md](SETUP.md)、[template/RUN.md](template/RUN.md) |
| 第二步整体（迁移 + 两种部署 + 端到端探针） | [../Transfer eva/README.md](../Transfer%20eva/README.md) |
| 两种部署下的架构恢复验证 | [../Transfer eva/common/run_model_both.py](../Transfer%20eva/common/run_model_both.py) |
| 端到端"仅凭攻击者探针"验证（5 模型 × 两部署） | [../Transfer eva/probe_e2e/probe_recovery_results.md](../Transfer%20eva/probe_e2e/probe_recovery_results.md) |

## 第一步 Expert_profiling/ 结构
| 路径 | 内容 |
|---|---|
| `src/` | 采集与 4 路探针：`mixtral_runtime` / `nvme_probe` / `pcie_probe` / `staging_probe` / `multi_probe` / `collect_*` |
| `raw_traces/L{00..31}/E{0..7}/results/*.jsonl` | 原始数据（256 个子目录统一收在 `raw_traces/` 下）：每(层,专家) cold-load 20 次、4 信道 + load 时间（exp01 的输入） |
| `experiments/01_whitebox_profiling/` | 冷加载域：信号物理本质=加载速度（SSD 放置决定）、落在 NVMe 信道 |
| `experiments/02_cache_regime_profiling/` | 缓存部署域：三路信道签名 → H2D 计数免疫、NVMe 只数 cold miss、GPU 常驻盲点（规律①②之源） |
| `build_artifacts/` | 从零重建外部大数据（下载权重→打包 expert_store→生成 probe_file）+ 自检 |
| `artifacts/` | `source_weights`/`source_metadata`（原始 Mixtral）+ `expert_store`（packed per-expert，~45G）；`probe_file.bin` 不随项目带出，可由 `build_artifacts/03` 生成 |
| `model_deployment/` · `template/` · `summary/` | 部署说明 · 采集/分析骨架+RUN · 报告 PDF |

## 第二步 Transfer eva/ 结构
| 路径 | 内容 |
|---|---|
| `common/` | 冻结规律 `arch_rules.py`、分类/恢复引擎 `moe_cache_sim.py`、**两部署恢复驱动 `run_model_both.py` + 统一恢复器 `verify_crossmodel_2tier.py`**、`compare_models.py`；`artifacts`/`expert_profiling`/`mixtral_infra` 软链自第一步 |
| `exp1_mixtral` … `exp5_granite/` | **跨模型迁移**；各 `results/arch_inference.json`（原始单次加载）+ `results/both_deployments.json`（**两种部署** SSD→GPU / SSD→DRAM→GPU 下的架构恢复验证，由 `common/run_model_both.py` 产出，分类→按部署选规律） |
| `probe_e2e/` | **端到端**：仅用攻击者自有 NVMe+PCIe 探针重建加载事件并恢复架构，覆盖 5 模型 × 两部署（统一恢复器 `probe_recover.py`；regime 320/320；2 级 L·k·shared 精确 3/5，3 级 decode-H2D 计数对缓存免疫=L·k、配合冷启动时的数据恢复 L 恢复 Mixtral/Qwen/DeepSeek 的 L/k/shared） |
| `report/` | 第二步报告 PDF/tex + 图 |

## 现状（截至 2026-12）
- **白盒规律**：信号物理本质=NVMe 读速度（由 SSD 物理放置决定）；缓存域三路信道签名 → 两条"完整流信道"部署规律（①两级数 NVMe、②三级数 H2D）。
- **跨模型迁移**：同一份冻结 `arch_rules` 盲恢复 5 个差异巨大的 MoE，骨架 (L±1, k, shared, 拓扑) 可恢复，E 为覆盖下界。
- **两种部署验证**：5 模型 × 两部署全部通过；shared 判定用**传输字节数**（无噪声）、三级周期**减 NVMe 读**对缓存免疫。
- **端到端探针**：Mixtral 上用攻击者探针跑通（H2D F1≈0.9998，L=32/k=2/E≥8/部署状态全对）。
- **已知盲区**：E 为下界（大池+短 prompt）；L off-by-`gpu_cap`（GPU 常驻静默）；expert 字节 ±10–19%；跨模型/硬件的端到端尚未验证；物理机制未钉到 LBA→NAND。

## 工程备注
- 两文件夹**非 git 仓库**；外部大数据（权重/expert_store/probe_file）不随项目带出，见 [SETUP.md](SETUP.md) 重建/重链。
- `common/arch_rules.py` 为**冻结**规律，不应改动；分类/恢复的应用层在 `moe_cache_sim.py` 与 exp0 脚本。
