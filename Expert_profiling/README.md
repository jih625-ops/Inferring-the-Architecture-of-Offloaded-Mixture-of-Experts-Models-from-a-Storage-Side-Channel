# Expert_profiling —— 第一步：已知模型白盒，提炼加载规律

本文件夹与 `../Transfer eva/` 是一个整体，构成一条两步 pipeline：

```text
第一步  Expert_profiling/             第二步  Transfer eva/
已知模型(Mixtral) 白盒观测     ──►     把规律冻结进 arch_rules.py，
每个 expert 怎么加载、有何规律          对未见模型仅凭侧信道盲推断架构
  └─ 产出：可迁移的加载规律 ───────────┘   (层/expert数/top-k/大小/shared/拓扑)
```

**本步（第一步）= 纯白盒实验**：在一个*已知*模型（Mixtral-8x7B，三级卸载）上，用 4 路信道探针
（NVMe / PCIe-H2D / staging-LLC / SSD-identity）并行计时，弄清每个 expert 怎么被加载、这几个信道各自是什么规律。
分两支白盒：冷加载域（exp01，每次强制真读 NVMe）与缓存部署域（exp02，正常带 DRAM 缓存）。产出供第二步迁移的加载规律：
- 侧信道信号的物理本质是 NVMe 读速度；因 exp01 冷加载（清缓存 + O_DIRECT，每次真读 NVMe）而落在 NVMe 信道；
  H2D 搬运恒定 → PCIe/LLC 全程噪声；命中缓存则无此信号；
- 加载快慢由 expert 文件在 SSD 上的物理放置决定（FTL/NAND 通道-plane），每层表现为一个快/慢差异；
- 缓存部署下（exp02）三路信道签名：GPU 常驻→两信道静默；host DRAM 命中→不读盘但仍 H2D；cold miss→NVMe+H2D。
  故 H2D 计数对缓存免疫（恒定）、NVMe 只数 cold miss（缓存越热漏得越多）、GPU 常驻是盲点——这正是第二步在真实
  三级部署下改用 H2D 计数数架构的依据。

> **规律如何流向第二步**：设备带宽标定、per-expert 加载时序特性、缓存域三路信道签名被第二步冻结进
> `../Transfer eva/common/arch_rules.py`；`Transfer eva` 的 `.venv`、Mixtral runtime/探针、artifacts 均软链自此。
> （缓存域信道规律在第一步 exp02 得到；而"架构恢复在缓存下是否存活、PCIe+SSD 合并反制、跨模型验证"是应用/稳健性
> 问题，属于第二步——见 `../Transfer eva/common/run_model_both.py`。）

## 从哪看起
- **项目总览 / 结构索引（跨两个文件夹，推荐先看）**：[PROJECT_MAP.md](PROJECT_MAP.md)
- **核心发现**：[FINDINGS.md](FINDINGS.md)（全 32 层）
- **实验实现与流程讲解**：[EXPERIMENTS.md](EXPERIMENTS.md) ← 从采集到白盒实验的完整说明
- **运行手册**：[template/RUN.md](template/RUN.md)（采集 + 分析怎么跑）
- **报告**：`summary/`（本项目报告 PDF）

## 目录
| 路径 | 内容 |
|---|---|
| `src/` | 采集与探针：`mixtral_runtime` / `nvme_probe` / `pcie_probe` / `staging_probe` / `multi_probe` / `collect_*` |
| `raw_traces/L{LL}/E{e}/results/` | 原始数据（32×8 个子目录统一收在 `raw_traces/` 下）：各一个 `L{LL}_E{e}_traces.jsonl`，每行一次 cold-load，含 4 个探针信道（nvme/pcie/staging/ssd）+ load 时间 |
| `experiments/01_whitebox_profiling/` | 冷加载域：物理本质(加载速度代理)、冷加载→NVMe 信道、放置决定快慢 |
| `experiments/02_cache_regime_profiling/` | 缓存部署域：三路信道签名——H2D 计数免疫、NVMe 只数 cold miss、GPU 常驻盲点 |
| `template/` | 采集(+分析)骨架与运行手册（见 RUN.md） |
| `summary/` | 汇总统计 + 本项目报告 PDF |
| `model_deployment/` | Mixtral offload runtime 部署说明 |
| `build_artifacts/` | 从零重建外部大数据（下载权重→打包 expert_store→生成 probe_file）+ 自检，见 `build_artifacts/README.md` |
| `artifacts/` | `source_weights`/`source_metadata`（原始 Mixtral）+ `expert_store`（packed per-expert，冷加载对象）；`probe_file.bin` 不随项目带出，可由 `build_artifacts/03_make_probe_file.py` 生成 |

## 一句话结论
侧信道信号的物理本质是 NVMe 读速度；因第一步冷加载（清缓存 + O_DIRECT）每次真读 NVMe，信号落在 NVMe 信道，
H2D 搬运恒定 → PCIe(H2D)/LLC 全程噪声。加载快慢由 expert 文件在 SSD 上的物理放置决定（FTL/NAND 通道-plane）。
带 DRAM 缓存时：H2D 计数免疫（恒定）、NVMe 只数 cold miss、GPU 常驻是盲点。
全程不需要 root（探针是用户态、`O_DIRECT` 读自己的文件）。

> 这些就是第二步要迁移的"信道规律"。至于 DRAM 缓存如何改变可见加载、架构恢复在真实缓存下是否存活、
> 跨模型验证——那是架构恢复的稳健性问题，归第二步 `../Transfer eva/common/run_model_both.py`。

## 当前堵点（截至 2026-12）
按"卡在哪、为什么卡、要解它需要什么"列出，供决定下一步优先级。

1. **端到端探针链路：5 模型 × 两部署已跑通，跨硬件未做。** 早期加载时序取自 runtime instrumentation。
   现已在 `../Transfer eva/probe_e2e/`（统一恢复器 `probe_recover.py`）用攻击者自有的 NVMe + PCIe 探针对真实
   推理（每层路由不同 expert、gpu_cap=1、host_cap∈{0,2,4,6}）端到端采集并恢复，共 320 次：regime 判定 320/320。
   纯探针恢复与部署强相关:**2 级**部署 L·k·shared 精确认定于 Mixtral/Qwen/DeepSeek(3/5,shared 5/5),OLMoE/Granite
   受 ~160µs 采样下限所限为开放项;**3 级**部署 DRAM 命中抹掉逐层节律,但 decode 段 H2D 计数对缓存免疫=L·k、配合冷启动
   (=二级)窗口的 L 恢复 Mixtral/Qwen/DeepSeek 的 L/k/shared(OLMoE/Granite 仍受分辨率墙所限;规律见 Exp02 报告)。仍未做：同机同模型以外的
   迁移——跨模型、不同 GPU/DRAM 容量、未知生成长度、并发干扰、只可见单探针；且 E=8 是"预填充可见下界恰好等于真值"、
   未一般化为全专家恢复，H2D 大小估计约 19% 误差。

2. **物理机制没钉到 LBA→NAND。** 已确定快/慢由文件在 SSD 的物理放置决定，但这是推断
   （FTL/NAND 通道-plane 映射），还没用无探针单文件读基准直接测出来。

3. **架构恢复：5 模型 × 两种部署全部验证通过（本轮已稳健化）。** 冻结规则对 5 个未见 MoE 做盲恢复，并在
   两种部署下各真机跑通（`../Transfer eva/common/run_model_both.py` + exp1–5 的 `both_deployments.json`）：
   L(±1)、k(=2/4/6/8)、有无 shared 全对，regime 两分(2tier/3tier)全对。此前"双峰→有 shared 在 2× 小 expert
   (DeepSeek) 上误报/漏报"已解决——改用 H2D 传输字节数（精确、无噪声）判 shared（2×/4× 整数比）；三级下自相关
   周期对缓存免疫（间隔减去该事件自身 NVMe 读时长，修掉 OLMoE k=8 被次谐波误判成 4）。仍存在的已知盲区：
   E 为覆盖受限下界（大池 + 短 prompt 激活不全）、L off-by-`gpu_cap`（GPU 常驻在两信道静默）、expert 字节 ±10–19%。
   待做：把恢复出的"架构"与 runtime 的调度/缓存习惯分开（干预实验）。

4. **工程/版本：** 项目不是 git 仓库（无版本控制）；132 MB 备份在易失的 scratchpad，重启可能被清。
