# EXPERIMENTS — 实验实现与流程讲解（第一步 / 已知模型白盒）

本文件从头讲清楚这部分（第一步 / **纯白盒**）实验**怎么实现、怎么串起来**：从 MoE 卸载部署 →
per-expert 冷加载采集 → 白盒分析实验（**01** 冷加载域：信号定性 + 机制；**02** 缓存部署域：三路信道签名）。
实验的假设、判据、结果表在各自 `NOTES.md`，核心发现在 [FINDINGS.md](FINDINGS.md)，运行命令在 [template/RUN.md](template/RUN.md)。

```
┌─ 部署 ──────────┐   ┌─ 采集 ───────────────┐   ┌─ 分析（白盒信道规律）───────────┐
│ Mixtral-8x7B    │   │ 对每个 (layer,expert)│   │ 01 信号是什么 / 在哪个信道        │
│ 三级卸载 runtime│──▶│ 冷加载 20 次，4 信道 │──▶│    / 物理根源 / 能分到多细         │
│ expert 在 NVMe  │   │ 探针并行计时         │   │ → 产出供第二步迁移的信道规律      │
└─────────────────┘   └ raw_traces/L{LL}/E{e} ┘   └───────────────────────────────┘
```

> 缓存部署下的**信道签名规律**在本步 exp02 得到（见 §3）；而"架构恢复在缓存下是否存活、PCIe+SSD 合并反制、
> 跨模型验证"是**应用/稳健性**问题，归第二步 `../Transfer eva/common/run_model_both.py`（原 `03_dram_cache_effect`）。

---

## 0. 实验平台与部署（`model_deployment/`, `artifacts/`, `src/`）

- **模型**：Mixtral-8x7B（AWQ4 量化），32 层 × 8 expert，top-2 路由，无 shared expert。
- **三级卸载**：expert 权重常驻 **NVMe**（`artifacts/expert_store`），推理按路由把用到的 expert
  经 **pinned host staging(DRAM) → GPU VRAM** 流式加载（`src/mixtral_runtime.py`）。每加载一个 expert =
  一次 NVMe 读 + 一次 H2D 拷贝，这就是侧信道的物理来源。显存若够大、模型常驻，就没有这些加载、信道也不存在。
- **量化权重的重排**：`src/awq.py` 把 AWQ 权重拆成 per-expert 文件重排进 NVMe；`probe_file.bin` 供 NVMe 探针读。

## 1. 采集实现（`src/`, `template/collect_template.py`）

**威胁模型**：同机的另一个进程，能对加载过程计时，但**不需要 root**——探针是用户态、`O_DIRECT`+QD1 读
**自己的文件**，读不到受害方任何数据。加载时序取自 runtime instrumentation（白盒可观测），且已验证无权限
NVMe 探针能重建该时序（|r|≈0.9）。

**四路并行探针**（`src/multi_probe.py` 封装，`dual_probe.py` 为早期两路版）：

| 探针 | 实现 | 测的是 |
|---|---|---|
| NVMe timing | 4 KiB `O_DIRECT` 读，周期 500µs（`nvme_probe.py`） | SSD 读竞争 → **expert 加载速度**（主信号） |
| PCIe H2D contention | 64 KiB memcpy，500µs（`pcie_probe.py`） | host→GPU 搬运竞争（恒定 87.28MB，噪声） |
| staging LLC Prime+Probe | 32 组，100µs（`staging_probe.py`） | staging buffer 的 LLC 占用（噪声） |
| SSD identity | 随机 4 KiB `O_DIRECT`，200µs | 偶尔抓到速度信号 |

**单次 cold-load 流程**（`src/collect_single_expert.py`）：① 全量 reset GPU+host 缓存，强制冷读；
② 启动四路探针，50 ms 前导；③ 加载**恰好一个** expert（无并发推理）；④ 50 ms 收尾、停探针；
⑤ 记一条 trace：`(layer, expert, load_us)` 真值 + 四信道延迟序列。

**批量采集**（`src/collect_all_layers.py`）：32 层 × 8 expert × 20 repeat = 5120 次，**一次批量跑**
（同一 runtime、共享探针，保证跨层同条件，~36 min）。输出统一收在 `raw_traces/L{LL}/E{e}/results/L{LL}_E{e}_traces.jsonl`
（每行一次 cold-load）。

> expert 文件每个 87.28 MiB、字节与内部张量布局完全一致 → 任何 per-expert 差异都不来自"大小不同"。

## 2. 实验 01 — 白盒 per-expert profiling（`experiments/01_whitebox_profiling/`）

**问**：每个 expert 的 trace 长什么样？哪些可区分？信号的物理根源在哪？
**做**：`src/whitebox_profiling.py` 读主数据集，逐信道算 per-(layer,expert) 统计、逐层两簇(fast/slow)可分度、
`corr(load, nvme_p99)`，出每信道热图 + 整体信号图 + 机制图 → `results/whitebox_summary.json`。
**结论（信号的物理本质）**：
- NVMe 信号本质 = **expert 加载速度的代理**（信号层 |corr(load,nvme)|≈0.9–1.0）——探针量的是加载快慢。
- 因第一步刻意冷加载（每次 load 前清 GPU+host 缓存、O_DIRECT 绕过 page cache，每次都真读 NVMe），信号**落在 NVMe 信道**；
  H2D 搬运恒定 87.28MB → PCIe 不随载速变化、LLC 全程噪声（测量条件所致）。
- 信号集中 **深层（L17–L31 + 早期 L10–L12）**，L26 塌陷。
- **放置决定快慢**：加载快慢由 expert 文件在 SSD 的**物理放置**（FTL/NAND 通道-plane）决定
  （文件大小全同 87.28MB、extent/GPU 槽位已排除）；第二步据此把加载时序用于架构恢复。
- 方法学修正：旧 ANOVA 为伪重复，per-repeat 重算后仅深层显著。

## 3. 实验 02 — 缓存部署下的信道签名（`experiments/02_cache_regime_profiling/`）

**问**：exp01 只在冷加载域（每次强制真读 NVMe）。正常**带 DRAM 缓存的三级部署**下，各信道按访问来源怎么响应？
**做**：第一步自采自析两段式——① `src/collect_cache_regime.py` 在已知模型 Mixtral（`gpu_cap=2`、`host_cap∈{0,2,4,6}`、
真实推理）采集逐来源访问计数 → `data/mixtral_cache_source_counts.json`；② `src/cache_regime_profile.py` 读该计数、
按 gpu/host/nvme 分解，导出三路信道签名 + 图。采集需 GPU+权重；仓库已带采好的 JSON，只做分析可直接跑 ②。
信道签名本身由 runtime `get()` 逻辑决定。
**结论（三路信道签名 + 三条缓存域规律）**：

| 访问情形 | NVMe 读 | H2D 拷贝 |
|---|:--:|:--:|
| GPU 常驻 | ✗ | ✗ |
| host DRAM 命中 | ✗ | ✓ |
| cold miss | ✓ | ✓ |

- **H2D 计数对缓存免疫**：`H2D=DRAM+nvme` 在 host=0..6 恒为 23035（host 命中不读盘但仍 H2D）→ 缓存免疫的 load 计数信道。
- **NVMe 只数 cold miss**：23035→9243（host=6 掉 59.9%）→ 单用 NVMe 在缓存下系统性少数。
- **GPU 常驻在两信道都静默**（恒 829）→ 恢复盲点：gpu_cap=k 每层约 k 个（exp0 恢复在 gpu=1 → off-by-1）。
- **这正是第二步在真实三级部署下改用 H2D 计数数架构的依据**（见 `../Transfer eva/common/run_model_both.py`）。

## 4. 贯穿始终的边界
- **白盒数据来源**：加载时序取自 runtime instrumentation；已证无权限 NVMe 探针可重建逐次加载
  时序（|r|≈0.9）。端到端"仅凭探针"链路见 `../Transfer eva/probe_e2e/`（5 模型 × 两部署;regime 320/320;2 级 L·k·shared 精确 3/5，3 级 decode-H2D 计数对缓存免疫=L·k、配合冷启动时的数据恢复 L 恢复 Mixtral/Qwen/DeepSeek 的 L/k/shared）。
- 第一步单模型（Mixtral）、单盘、`gpu_capacity=1`。
- 不需要 root；`drop_caches` 为可选增强（未做）。标签只用于**验证**，推断全程不用标签。
