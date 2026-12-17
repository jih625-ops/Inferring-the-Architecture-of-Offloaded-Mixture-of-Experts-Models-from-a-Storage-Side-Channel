# 白盒 per-expert profiling — 发现（全 32 层）

数据：`L00–L31 × E0–E7`，各 20 次 **cold-load** repeat，4 信道（NVMe / PCIe / SSD / staging）+ load 时间。
全部 32 层在**一次批量运行**（`src/collect_all_layers.py`，35.9 min，同一 runtime/探针）下采集，跨层条件一致。
**冷加载条件**（关键前提）：每次测量前 `expert_layer.reset(gpu=True, host=True)` 清空 GPU+host 缓存 →
每次 load 都是保证的 cache miss；加载路径 `NVMe --[O_DIRECT]--> pinned staging --[H2D]--> GPU`，
**O_DIRECT 还绕过 OS page cache**。所以每次 load 都真去读了 NVMe——这是下面"信号落在 NVMe"的前提。
复现：`.venv/bin/python experiments/01_whitebox_profiling/src/whitebox_profiling.py`
→ `experiments/01_whitebox_profiling/{results,figures}/`。

---

## 1. 核心规律：NVMe 信号 = expert 加载速度的代理

- 在**信号层**上，NVMe 探针 P99 与 load 时间的相关系数 |r| 普遍 0.9–1.0（如 L24 −0.99、L28 −1.00、L30 −0.99）。
- 机制：expert 加载越快 → 同样 88 MB 在更短窗口内从 NVMe 读完 → 瞬时 I/O 越突发 → 并发探针被挤占越多 →
  P99 越高。探针读出的是"**这次加载多快**"。
- **这条是接到第二步的核心规律**：探针 = 加载速度计 → 无权限 NVMe 探针能重建加载事件时序 →
  第二步据此数架构（计数/时长/拓扑）。
- 图：`figures/proxy_load_vs_nvme.png`。

## 2. 冷加载下，信号落在 NVMe 信道

每信道"两组可分度 > 0.8"的层数（共 32 层）：

| 信道 | #层 >0.9 | #层 >0.8 | 峰值 |
|---|---:|---:|---:|
| **load_ms**（直接真值） | 13 | 15 | 1.000 |
| **nvme_p99**（探针代理） | 8 | 11 | 0.994 |
| ssd_p99（SSD 探针） | 1 | 3 | 0.994 |
| pcie_p99（H2D 竞争） | 0 | 0 | 0.694 |
| stg_med（LLC prime+probe） | 0 | 0 | 0.731 |

- **为什么是 NVMe**：第一步刻意冷加载（reset + O_DIRECT，见开头），每次 load 都真读 NVMe，所以载速差异
  体现在 NVMe 探针上（测量条件所致）。
- **为什么 PCIe/LLC 不带信息**：H2D 搬运是固定 87.28 MB、带宽稳定，跨 expert 近乎恒定 → 不随载速变化；
  LLC（staging）全 32 层接近随机。可区分的"快/慢"变化落在 **NVMe 读时长**（放置相关），不在恒定的 H2D 拷贝。
- SSD 探针只在少数层（如 L18–L21）点亮 → 这正是旧 "SSD Identity Probe ~31%" 的来源：它偶尔抓到了
  NVMe 读速度信号，但只在几层。
- **推论（接第二步）**：信号依赖"这次 load 真去读了 NVMe"。若 expert 命中缓存（host DRAM 命中 / 常驻 GPU），
  就没有 NVMe 读、也就没有 NVMe 信号——这正是第二步在带 DRAM 缓存时改用**缓存免疫的 H2D(PCIe) 计数**恢复架构的原因。
- 图：`figures/channel_*.png`（每信道一张 layer×expert 热图）、`figures/overall_signal.png`（整体逐层）。

## 3. 信号集中在深层，不是 L31 独有

- **信号集中在 L17–L31 一大块 + 早期 L10–L12 一个尖峰**；早/中层（L00–L09、L13–L16）基本无信号。
- 深层里 **L26 是个明显塌陷**（可分度掉回 ~0.6），说明不是单调随深度增强。
- 推翻了 3 层时"只有 L31 有信号"的印象——那只是采样太稀。

## 4. 加载快慢由 expert 文件在 SSD 上的物理放置决定

- 一层内 8 个 expert 在信道上呈现一个 **快一簇 / 慢一簇** 的分组（组级可分度在信号层 0.8–0.99）。
- 快/慢由 **expert 文件在 SSD 上的物理放置**（FTL/NAND 通道-plane 映射）决定，不是某个 expert 内在更快；
  已排除文件大小（全同 87.28 MB）、文件系统 extent 位置、GPU 槽位（reset 后恒取槽 0）。
- **含义**：这确立了信号的物理来源（放置 → 速度）；第二步据此把加载时序直接用于架构恢复
  （层数 / expert 数 / top-k / 大小 / 拓扑）。

## 5. 缓存部署域规律：H2D 计数免疫、NVMe 少数、GPU 常驻盲点

§1–§4 都在**冷加载**域（每次强制真读 NVMe）。在正常**带 DRAM 缓存的三级部署**下，信道响应按访问来源分三路
（由 runtime `get()` 决定）：**GPU 常驻**→两信道静默；**host DRAM 命中**→不读盘但仍 H2D；**cold miss**→NVMe+H2D。
在 Mixtral 上实测（gpu_cap=2，32 提示词，host_cap∈{0,2,4,6}，总访问 30,655）：

| host_cap | GPU 命中 | DRAM 命中 | NVMe 读 | **H2D=DRAM+NVMe** | NVMe↓% |
|---:|---:|---:|---:|---:|---:|
| 0 | 7620 | 0 | 23035 | **23035** | 0.0 |
| 2 | 7620 | 630 | 22405 | **23035** | 2.7 |
| 4 | 7620 | 6808 | 16227 | **23035** | 29.6 |
| 6 | 7620 | 13792 | 9243 | **23035** | 59.9 |

- **H2D 计数对缓存免疫**（恒 23035）→ host 命中虽不读盘仍要 H2D 搬上 GPU，所以 H2D 数 = 所有非 GPU 常驻 load。
  **这是第二步在真实三级部署下改用 H2D 计数数架构的依据。**（此为运行时访问来源账本，非独立 PCIe 探针检测数。）
- **NVMe 只数 cold miss**（23035→9243）→ 缓存越热漏得越多，单用 NVMe 会系统性少数。
- **GPU 常驻在两信道都静默**（恒 7620）→ 恢复盲点：gpu_cap=k 每层约 k 个盲点（exp0 恢复在 gpu=1 → off-by-1）。
- **收成两条「完整流信道」部署规律**（纯计数派生，`results` 的 `deployment_complete_stream`）：
  **① 两级 SSD→GPU** host=0 无 DRAM → NVMe==H2D、host命中=0 → **SSD 读流=完整流(1:1)，直接数 NVMe**；
  **② 三级 SSD→DRAM→GPU** host≥1 → NVMe 漏、H2D 恒定 → **只有缓存免疫的 H2D 是完整流，改数 H2D**。
  第二步据此做恢复验证：`../Transfer eva/common/run_model_both.py`（真实模型 × 两种部署，规律①/②）。
- **再挖 `perlayer_nvme` 逐层结构，得四条更深规律**（纯计数，`results` 的 `perlayer_regularities`）：
  ① 每层量子稳定（CV=5.1%、无层位偏置）；② 缓存逐层近均匀削减（热专家驱动、层无关）；
  ③ **计数恒等式 `L=冷prefill总load÷每层量子(≈E)=32`** → 两级(host=0)下层数可纯计数定（已真·Mixtral 验证全对）；
  ④ gpu常驻恒定+DRAM命中率单调 → **可反推部署配置**（新预测目标）。
  - ⚠️ 真·Mixtral 验证发现：计数恒等式的 L **仅两级成立**；真实缓存下每层量子的**分块估计会崩**（过分段），
    故三级下该式失效（模拟器曾高估为 100%）。但其依赖的 `prefill_h2d=256`、总 H2D≈937 **真实缓存免疫**成立。
  - ✅ **缓存下的层数/k 已改由「自相关周期法」解决**（第二步两部署验证）：decode step 内每层恰 k 个 H2D → 间隔序列周期 k，
    k=自相关第一个正局部峰（lag-1 恒负、lag-2 恒正，缓存下符号保持）→ `L=round(每步H2D/k)`、`E=round(prefill/L)`。
    真·Mixtral 在 host=0/2/4/6 **全档恢复 (31,8,2)=真值**（L 的 off-by-1=GPU 常驻盲点），不再依赖会被缓存扰动的绝对阈值分段。
- 实验：`experiments/02_cache_regime_profiling/`（第一步自采自析：`collect_cache_regime.py` 在 Mixtral 采集 → `cache_regime_profile.py` 分析）。

## 6. 现状与下一步

**已完成**：
- ✅ 冷加载域信号定性 + 逐层可分度 + 机制（§1–§4）。脚本 `experiments/01_whitebox_profiling/src/whitebox_profiling.py`。
- ✅ 缓存部署域三路信道签名（§5）。脚本 `experiments/02_cache_regime_profiling/src/cache_regime_profile.py`。
- ✅ 跨模型迁移 → 已在第二步 `../Transfer eva/` 完成（冻结 `arch_rules` 盲恢复 5 个 MoE 架构）。

**仍未做**：
- **物理定位**：对信号层 expert 文件做无探针单文件读基准（ioping/fincore），把 load 速度钉到 LBA→NAND 通道。
