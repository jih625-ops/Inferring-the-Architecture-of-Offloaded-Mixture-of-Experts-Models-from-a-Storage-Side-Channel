# experiment 02 — 缓存部署下的信道加载签名（第一步·缓存域规律）

**问**：第一步 exp01 只刻画了**冷加载**域（每次 `reset` + O_DIRECT，每次都真读 NVMe）。
那在**正常带 DRAM 缓存的三级部署**下，每次 expert 访问走哪条路、各信道怎么响应？

**做**：两段式、都在第一步自有——
① `src/collect_cache_regime.py`：在**已知模型 Mixtral-8x7B**（第一步 runtime/artifacts）上**自行采集**，
   固定 `gpu_capacity=2`、`host_capacity ∈ {0,2,4,6}`、同一组 prompt 真实推理 → `data/mixtral_cache_source_counts.json`；
② `src/cache_regime_profile.py`：读该计数，按访问来源（gpu/host/nvme）分解，导出三路信道签名 + 三条规律 + 图。
（采集需 GPU+权重；仓库已带采好的 JSON，只做分析可直接跑 ②，无需 GPU。信道签名本身由 runtime `get()` 决定。）

> **分工**：**本实验**（第一步）= 自采自析，得到"带缓存时各信道怎么响应"的规律；
> **exp0**（第二步 `../Transfer eva/`）= 直接引用这条规律，验证架构恢复在缓存下是否存活 + 跨模型迁移到 Qwen。

## 三路信道签名（由 runtime `get()` 决定）

| 访问情形 | NVMe 读 | H2D 拷贝 | 说明 |
|---|:--:|:--:|---|
| **GPU 常驻** | ✗ | ✗ | 命中 `gpu_entries`，两条信道都静默 |
| **host DRAM 命中** | ✗ | ✓ | `_host_data` 命中 host 缓存，无落盘读，但仍需 H2D 搬上 GPU |
| **cold miss** | ✓ | ✓ | O_DIRECT 落盘读 + H2D（exp01 的冷加载恒在此情形） |

## 关键结论（Mixtral, gpu_cap=2；32 提示词，总访问 30,655）

| host_cap | gpu(常驻) | host(DRAM命中) | nvme(cold miss) | **H2D=host+nvme** | NVMe↓% |
|---:|---:|---:|---:|---:|---:|
| 0 | 7620 | 0 | 23035 | **23035** | 0.0 |
| 2 | 7620 | 630 | 22405 | **23035** | 2.7 |
| 4 | 7620 | 6808 | 16227 | **23035** | 29.6 |
| 6 | 7620 | 13792 | 9243 | **23035** | 59.9 |

1. **H2D 计数对 DRAM 缓存免疫**：`H2D = host + nvme` 在 host=0..6 恒为 **23035**——因为 host 命中虽不读盘、
   但仍要 H2D 搬上 GPU。→ **H2D 是缓存免疫的 load 计数信道**（第二步据此在缓存下数架构）。此为运行时访问来源账本，非独立 PCIe 探针检测数。
2. **NVMe 只数 cold miss**：23035 → 9243，缓存越热漏得越多（host=6 掉 59.9%）。
   → 单用 NVMe 在缓存下会**系统性少数** load（exp0 §2 的 NVMe-only 恢复在 host=6 崩掉即此因）。
3. **NVMe/H2D 之差 = host DRAM 命中数**（0→1710）；**GPU 常驻在两条信道都静默**（恒 829）
   → 这是恢复的**盲点**：gpu_cap=k 时每层约 k 个 expert 不可见（exp0 恢复在 gpu=1 → off-by-1）。

- 图：`figures/cache_regime.png`（左：访问来源堆叠；右：H2D 恒定 vs NVMe 随缓存下降）。
- 复现：`.venv/bin/python experiments/02_cache_regime_profiling/src/cache_regime_profile.py`

## 两种部署拓扑的「完整流信道」（白盒规律，本实验数据纯计数派生）

把上面的签名按**部署拓扑**收成两条规律——核心是"哪条信道承载**完整的计算流**"（= 所有非 GPU 常驻的
expert load = `host + nvme` = H2D 计数）。第二步两部署验证 的恢复就直接建立在这两条之上。

| 部署 | 完整流信道 | 本实验证据 |
|---|---|---|
| **① 两级 SSD→GPU**（host=0，无 DRAM） | **SSD 读（NVMe）** | host 命中=0 → NVMe=23035 == H2D=23035 → SSD 读流 = 完整流(1:1) |
| **② 三级 SSD→DRAM→GPU**（host≥1，有 DRAM） | **H2D（缓存免疫）** | 命中不下盘 → NVMe 9243…22405 < H2D 恒 23035 → 只有 H2D 完整 |

- **规律①（两级）**：没有 DRAM 中间层 → 每次计算恰好一次 SSD 读 → **直接数 NVMe** 就能数全。
- **规律②（三级）**：缓存命中漏掉 SSD 读 → **改数缓存免疫的 H2D**（NVMe 仅剩 cold miss，用于去混杂分段）。
- 两条共有硬盲点：GPU 常驻 expert 两信道皆静默 → off-by-`gpu_cap`。
- 派生写进 `results/cache_regime_signature.json` 的 `deployment_complete_stream` 字段（跑 `cache_regime_profile.py` 复现）。

> **边界**：本实验是第一步**白盒规律**（在已知 Mixtral 上数各信道计数，不做恢复、不依赖 `arch_rules`）。
> 把这两条规律**用于盲恢复架构**（先分类部署、再路由到规律①/②，算 L/E/k）属第二步的**验证实验**：
> 见 `../../../Transfer eva/common/run_model_both.py`——真实模型 × 两种部署（Mixtral/Qwen/Granite）上验证恢复，
> 其中规律②的自相关周期法由 Mixtral(k=2) 推广到 Qwen(k=4)。

## 逐层结构的更深规律（挖 `perlayer_nvme`，纯计数、不调用 arch_rules）

聚合计数之外，数据里每个 host_cap 还带 **32 层逐层的落盘读计数**。再挖出四条：

| # | 规律 | 本实验证据 |
|---|---|---|
| **①每层量子稳定** | 冷态每层 load 计数是稳定量子（低 CV、无层位偏置）→ 时间线 = 一串等量块 | mean=719.8，**CV=3.6%**，层位相关=−0.07 |
| **②缓存削减逐层近均匀** | DRAM 按近似同一比例逐层削减（热专家驱动、层无关）→ 逐层 shape 保留、仅整体缩放 | NVMe 保留比 host2=97.3%、host4=70.4%、host6=40.1% |
| **③计数恒等式定 L** | **L = 总 H2D load ÷ 每层量子(≈E)** → 纯计数定层数 | 23035 ÷ 719.8 = **32**（真 L=32）。注：此处总 load 统计全部提示词+生成步、每层量子借运行时层号分桶，非纯探针恢复 |
| **④反推部署配置** | gpu 常驻计数恒定 → gpu_cap 可辨；DRAM 命中率随 host_cap 单调 → 反推缓存配置 | gpu 恒 7620；DRAM 命中率 0→2.7→29.6→59.9% |

- **③是关键**：它把"层数"从**时序间隔分段**（抖动敏感）换成**计数**（抖动+缓存双免疫）。
  第二步两部署验证 据此在真实模型上验证三级恢复——见 `../../../Transfer eva/common/run_model_both.py`。
- **④是新预测目标**：攻击面从"架构指纹"扩到"**部署配置指纹**"（gpu_cap / 缓存大小）。
- 派生写进 `results/cache_regime_signature.json` 的 `perlayer_regularities` 字段（跑 `cache_regime_profile.py` 复现）。

## 与 exp01 的关系（两支白盒规律）

- exp01（冷加载域）：NVMe P99 = 加载速度代理 → 无权限探针能重建 load 时序；per-expert 只到快/慢两簇(~1bit)。
- exp02（缓存域，本实验）：带缓存时 **H2D 计数免疫、NVMe 少数、GPU 常驻盲点**；按部署收成上面**两条完整流信道规律** → 第二步在真实三级部署下改用缓存免疫的 H2D 计数来数架构的依据。
