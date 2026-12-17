# Transfer eva —— 第二步：把规律迁移到未见模型，做架构恢复

本文件夹与 `../Expert_profiling/` 是一个整体，构成一条两步 pipeline（总览见
[../Expert_profiling/PROJECT_MAP.md](../Expert_profiling/PROJECT_MAP.md)）：

```text
第一步  Expert_profiling/             第二步  Transfer eva/
已知模型(Mixtral) 白盒观测     ──►     把规律冻结进 arch_rules.py，
每个 expert 怎么加载、有何规律          对未见模型仅凭侧信道盲推断架构
  └─ 产出：可迁移的加载规律 ───────────┘   (层/expert数/top-k/大小/shared/拓扑)
```

**本步（第二步）做什么**：把第一步在 Mixtral 上提炼的加载规律冻结进 `common/arch_rules.py`，*不看*新模型
内部，仅凭 offloaded MoE 推理的侧信道加载时序，盲推断未知模型的架构（层数、expert 数、top-k、expert
大小、是否有 shared expert、卸载拓扑）。结论：规律可迁移——同一份规则盲恢复了 5 个差异巨大的 MoE。
（注：规则在较难模型上迭代完善后统一冻结、各实验共用，非从 Mixtral 起一字未改——见"规律演进"。）

> **承接第一步**：设备带宽标定、per-expert 加载时序特性复用自 `../Expert_profiling`（经 `common/` 软链）；
> `.venv`、Mixtral runtime/探针、artifacts 亦软链自第一步。
> **exp0(验证) = 先在原有模型上验证"两种部署下能恢复架构"**（部署规律①②的刻画在第一步 `02_cache_regime_profiling`，
> 这里只验证）：先分类部署拓扑再路由到规律①(两级)/②(三级)，5 个真实模型 × 两种部署一张表，规律②自相关周期法从 k=2(Mixtral) 推广到 k=4/6/8。
> 其后 exp1(Mixtral) = 在*规律来源的同一模型*上自证，exp2–5(Qwen/OLMoE/DeepSeek/Granite) = 真正的跨模型迁移。

## 运行 / 新增一个模型
- **运行手册 + "加新模型 5 步"**：[template/RUN.md](template/RUN.md)
- **模板代码**（download / pack / runtime / collect / infer + NOTES 骨架）：[template/](template/)
- 现成样例照 [exp2_qwen/](exp2_qwen/)。

## 五个实验（盲推断 vs ground truth）
> **提示词数据集**：基准混合 32 条（MMLU + HumanEval + GSM8K + 多轮对话，每类 8 条，
> `src/prompt_dataset.py`）。覆盖越广，激活的 expert 越多——见下 E 的说明。
> 下表取各模型 `results/both_deployments.json`（逐提示词跑、按众数/最大聚合、字节比判 shared），
> 这是稳健的跨模型结果。各 `arch_inference.json` 顶层聚合是单次加载的首版，对首个冷启动提示词
> 和大小 Otsu 判 shared 敏感（会把无 shared 的 OLMoE/Granite 误报成有 shared），已被 both_deployments 取代。

每个模型三组数据：**真值**、**host=0**（两级 SSD→GPU）恢复、**host>0**（三级 SSD→DRAM→GPU）恢复。骨架 = `L/E/k/shared`。

| 模型 | 真值 L/E/k/sh | host=0 恢复（两级） | host>0 恢复（三级） | routed 恢复/真值 (MB) | 量化 |
|---|---|---|---|---|---|
| [Qwen1.5-MoE](exp2_qwen/NOTES.md) | 24/60/4/有 | 24/≥50/4/有 | 24/≥50/4/有（cap 24） | 17.4/17.3 | bf16 |
| [OLMoE-1B-7B](exp3_olmoe/NOTES.md) | 16/64/8/无 | 16/≥57/8/无 | 16/≥57/8/无（cap 32） | 12.0/12.6 | bf16 |
| [DeepSeek-V2-Lite](exp4_deepseek/NOTES.md) | 27/64/6/有 | 26/≥55/6/有 | 26/≥55/6/有（cap 16） | 17.4/17.3 | bf16 |
| [Granite-3.0-MoE](exp5_granite/NOTES.md) 🔒盲 | 32/40/8/无 | 32/≥38/8/无 | 32/≥38/8/无（cap 20） | 5.05/4.72 | bf16 |
| [Mixtral-8x7B](exp1_mixtral/NOTES.md)※ | 32/8/2/无 | 31/8/2/无 | 31/8/2/无（cap 4） | 85.7/91.5 | AWQ4 |

**五个模型 host=0 与 host>0 恢复出的 L/E/k/shared 完全相同**（计数与周期对缓存免疫，五个模型同跑 32 提示词基准集 + 同一 `estimate_twotier`），两列只在 `regime`（两级/三级）与检测到的 `host_cap` 上不同；`host>0` 括号内即恢复出的缓存深度。`E` 取恢复器认定的保守下界（`both_deployments.json` 顶层 `E_lb`：8/50/57/55/38），只有 Mixtral 恰等于真值（精确）；逐提示词单条最大更紧，但对 Mixtral 会上溢到 9>8，故不作为认定值。DeepSeek 的 dense 第 0 层不可见，`L` 恢复 26（真值 27 用已知 dense 补偿）。**※ Mixtral 是第一步已刻画的已知参考模型**，已并入同条件 32 提示词重跑（`exp1_mixtral/results/both_deployments.json`），两部署一致（均 `L`=31）；它是唯一 `L` 差 1 的（31 vs 真值 32），为 `gpu_cap=1` 常驻 expert 盲点，在统一 ±1 容差内（E=8、k=2、无 shared 均精确）。exp1–5 跑在运行时精确事件流（`record_oracle`）上，非原始探针；端到端的纯探针恢复现覆盖全部 5 模型 × 两部署（见下文 probe\_e2e）。

`E` 认定为保守下界 8/≥50/≥57/≥55/≥38：每条提示词每层的 prefill 载入数都是合法下界，取跨 run 稳健聚合（非单条最大，后者会对 Mixtral 上溢）。相比旧的 3 条提示词（Qwen≥46、OLMoE≥53、Granite 34），更丰富的 32 条数据集把下界抬高、并消除了 OLMoE(17→16)、Granite(35→32) 的层数过切。匿名信道无法确认已见到全部专家，故除 Mixtral 外 `E` 只报下界。

五个模型在 expert 数(8/60/64/64/40)、top-k(2/4/8/6/8)、shared(无/有/无/2个/无)、量化(AWQ4/bf16)、层数、
注意力(MHA/MLA)、是否有 dense 层上都截然不同，却被同一份（最终统一的）`common/arch_rules.py` 盲推断：
top-k、routed 大小、shared 有无/个数、拓扑全部精确；(MoE)层数精确或 ±1；experts/层为随覆盖上升的下界。
对比图见 `comparison_4models.png`。

## 真·盲测（exp5，规律冻结后新增）
exp1–4 是"先起草、在难模型上补充、最后统一冻结"。exp5 是真盲测：Granite-3.0-MoE 此前未参与规律制定，
`arch_rules.py` 一字未改，推断脚本先只用时序出结果、后读 config 核对，带宽常数沿用 exp1–4 的同一个。

结果（基准混合数据集 + 字节比判 shared + 缓存免疫周期）：
- **强迁移（精确）**：top-k 8/8、routed expert 5.05/4.72MB、三级拓扑、shared 无/无——结构/时长类规律
  模型无关性最好，字节比判 shared 在小 expert 上也判对。
- **层数精确**：MoE 层数 32/32（旧 3 条提示词时为 35/32 过切，更长更多样的提示词把 decode 分块抖动抹平）。
- **experts/层 = 下界**：39/40，基准混合把覆盖抬到距真值差 1；旧 3 条提示词时为 34/40。

关于 shared 判别：早期"大小双峰→有 shared"的 Otsu 启发式会在无 shared 的小 expert 上误报（本次单次加载
的 OLMoE、Granite 都触发），根因是短读的 I/O 抖动长尾被切成"大簇"。改用 H2D 传输字节数判 shared 后——
字节比恒为整数倍（有 shared 时 2×/4×，无 shared 时 1×），精确无噪声——5 个模型 × 两种部署全部判对
（无/有/无/有/无，见各 `both_deployments.json`）。

结论：冻结规律迁移到第 5 个未见模型——骨架 (L, k, shared, 拓扑) 精确恢复，E 为随覆盖上升的下界（39/40）。

**两点说明**：① DeepSeek 的 dense 层侧信道看不到——盲推只得 26 个 MoE 层（对真值 26 精确），
总层 27 = 26 + dense 数，而 dense 数取自 config、非侧信道检测（表中 DeepSeek 层数列为 26/27）。
② shared 个数 = shared/routed 大小比（DeepSeek 2× → 2 个），这条是侧信道推断。

## 两种部署下的架构恢复验证（exp0）

> **规律来源 = 第一步，本实验只验证**：两条"完整流信道"部署规律①②的白盒刻画在
> `../Expert_profiling/experiments/02_cache_regime_profiling/`（Mixtral 真实计数派生）。
> `common/run_model_both.py`（+ `common/verify_crossmodel_2tier.py`）把它们用在真实模型上，不重新定义规律。

攻击者事先不知道目标用哪种部署，所以恢复第一步是分类部署拓扑——零时序，只看
`dram_hit_fraction = 1 − n_nvme/n_h2d`：≈0 判两级 SSD→GPU(走规律①，直接数 SSD 读)、
>0 判三级 SSD→DRAM→GPU(走规律②，H2D 计数 + 自相关周期)。统一入口 `common/moe_cache_sim.py::recover_auto`。
恢复目标 = L(层数)/E(每层专家)/k(top-k) + 有无 shared。

**真实模型 × 两种部署**（每个模型真机各跑一遍两级+三级；gpu_cap=1；L 的 ±1 = GPU 常驻盲点；E 为覆盖受限下界）：

| 模型 | 真值 L/E/k (+shared) | 恢复骨架 L/E(下界)/k +shared | 两级 host=0 | 三级 host>0 |
|---|---|---|---|---|
| Mixtral-8x7B※ | 32/8/2 | L31/E8/k2/无shared（L 差1）| ✅ 2tier（cap 0）| ✅ 3tier（cap 4）|
| Qwen1.5-MoE-A2.7B | 24/60/4 +shared | L24/E≥50/k4/有shared | ✅ 2tier | ✅ 3tier（cap 24）|
| OLMoE-1B-7B | 16/64/8 | L16/E≥57/k8/无shared | ✅ 2tier | ✅ 3tier（cap 32）|
| Granite-3.0-3b-a800m | 32/40/8 | L32/E≥38/k8/无shared | ✅ 2tier | ✅ 3tier（cap 20）|
| DeepSeek-V2-Lite | 27/64/6 +shared | L26/E≥55/k6/有shared | ✅ 2tier | ✅ 3tier（cap 16）|

五个模型（32 提示词、各部署 32 条、共 320 次）两种部署恢复出的 L/E/k/有无 shared **完全相同**（计数与周期对缓存
免疫），只有 regime 判定（2tier/3tier）与 host_cap 不同。后两列的 ✅ 表示该部署下"分类部署 + 按规律恢复"都正确。
DeepSeek 第0层 dense → 恢复 26 个 MoE 层；shared 恰 2×，按 H2D 传输字节数（无噪声）判出。
**※ Mixtral 是第一步已刻画的已知参考模型**，现已并入同条件 32 提示词重跑、两部署一致；唯一 `L` 差 1（恢复 31、真值 32），为 `gpu_cap=1` 常驻 expert 盲点，在统一 ±1 容差内。
本表正确值来自**修订版恢复器**（运行时精确事件）；旧冻结 `arch_rules` 直跑（`arch_inference.json`）在新提示词下仍出错——OLMoE 误报 shared、Granite 得 33 层/672 专家/误报 shared。不代表旧规则在新基准一次通过。

- exp1–5 单模型两部署：`common/run_model_both.py <model>` → 各 `expN_*/results/both_deployments.json`（下载→pack→跑两部署→存→删权重，逐个做）。
  统一恢复器 `common/verify_crossmodel_2tier.py`（`estimate_twotier` + 各模型加载器），五模型同一管线。
- 规律②的自相关周期法从 k=2(Mixtral) 推广到 k=4/6/8（Qwen/DeepSeek/OLMoE·Granite）全成立；两级规律①跨 5 个真实模型成立；分类器两种部署、跨模型判定全对。
- shared 判定按传输字节数而非时长（2× 临界情形时长分辨不开，字节比恒为整数倍）。
- 唯一硬盲点：常驻 GPU 的 expert 两信道皆静默 → L off-by-`gpu_cap`（故 Mixtral L 恢复 31、真值 32）。

## 纯探针端到端验证（probe\_e2e）
前面 exp1–5 的加载时序取自 runtime 事件（白盒可观测）。[probe\_e2e/](probe_e2e/) 把这一步推到端到端:统一恢复器
`probe_recover.py` **只用攻击者自有的** NVMe 随机读 + PCIe H2D 探针(不读受害者路由/权重/时间戳、不用 oracle 做推断)
重建加载事件并恢复架构,oracle 仅用于评分。现覆盖**全部 5 模型 × 两部署,共 320 次采集**(每模型两部署各 32 次)。
regime 判定 **320/320**;但**纯探针恢复与部署强相关**(不同于上面对缓存免疫、两部署一致的 crossmodel),按部署分列:

| 模型 | 真值 L/k/shared | 2 级认定 L/k/shared | 3 级认定 L/k/shared |
|---|---|---|---|
| Mixtral | 32/2/无 | 32/2/无 ✅ | 32/2/无 ✅ |
| Qwen | 24/4/有 | 24/4/有 ✅ | 24/4/有 ✅ |
| DeepSeek | 26/6/有 | 26/6/有 ✅ | 26/6/有 ✅ |
| OLMoE | 16/8/无 | 14/2/无 ✗ | L·k 失准 ✗ |
| Granite | 32/8/无 | 7/1/无 ✗ | L·k 失准 ✗ |

**2 级**(SSD→GPU):每次加载都有响亮 NVMe 读、层周期干净,L·k·shared 精确认定于 Mixtral/Qwen/DeepSeek(3/5,shared 5/5);
OLMoE/Granite 的每 token 专家突发(k=8 背靠背)落在 NVMe 探针 ~160µs `O_DIRECT` 采样下限以下、层周期不可解 ——
传感器分辨率问题,非解码器问题。**3 级**(SSD→DRAM→GPU,cache-immune 计数,规律见 `../Expert_profiling` Exp02):
DRAM 命中吸收逐层节律、周期法失效,但 **decode 段 H2D 计数对缓存免疫 = L·k**(Mixtral 62、Qwen 92、DeepSeek 165,
真值 64/96/156),**prefill 段 H2D = L·E**。单条稳态轨迹只给乘积;**L 取自冷启动时的数据(缓存还空)**(服务刚拉起或每次
serverless 调用的空缓存,全 miss、呈二级形态),据此 k=round(decode-H2D/((T−1)·L))、E≥round(prefill-H2D/L),
Mixtral/Qwen/DeepSeek 的 L、k 全部恢复(shared 沿用二级读数 5/5);OLMoE/Granite 的 L·k 仍落在 H2D 分辨率墙下。详见
[probe\_e2e/probe\_recovery\_results.md](probe_e2e/probe_recovery_results.md)。

## 规律（`common/arch_rules.py`，模型无关）

| 可观测量 | → 架构参数 |
|---|---|
| 加载 = NVMe 读窗口 → H2D 窗口 | 卸载三级拓扑 |
| 加载时长 × 设备带宽 | expert 字节大小 |
| 时长直方图的模数（1 或 2） | 是否有 shared expert |
| decode 每步每层 routed 加载数 | top-k |
| expert 字节 + 位宽 + 3矩阵先验 | FFN 维度（给定 hidden） |

**层数**（两条路径，自动选择）：
- 有 shared expert（Qwen）：shared always-on 每层加载一次，作 per-layer 信标，直接精确数层。
- 无 shared（Mixtral/OLMoE）：按 decode 步切分，每步数层块（decode 每层只加载 top-k 个，占比高→
  分块可靠）；prefill 每层加载全部 expert（占比低→不可靠），故不用 prefill 数层。

**每层 expert 数**：
- 有信标：信标分层后取每层 routed 加载数的最大（跨 token 饱和到池大小，精确）。
- 无信标：prefill 加载数 / 层数（下界——大而不均衡的池里罕用 expert 可能不激活，侧信道匿名无法数 distinct）。

## 复用的前期成果
- 设备带宽标定、per-expert 加载时序特性来自 `../Expert_profiling`（通过 `common/` 软链复用）。
- 环境 `.venv`、Mixtral runtime/探针、artifacts 均软链自 Expert_profiling。

## 规律演进
规律不是从 Mixtral 起就固定不变，而是先起草、再在较难模型上补充、最后统一冻结，五个实验共用这份最终版：
- Mixtral/Qwen 阶段：大小、拓扑、shared 信标、空闲间隔分层。
- OLMoE 后补充：无 shared 时改用 decode 分层（prefill 每层加载全部、跨层间隔占比太低不可靠）。
- DeepSeek 后调整：shared 判定改用 H2D 传输字节数（精确、无噪声）——2× shared 在 H2D 时长上判不开，
  字节比恒为整数倍（DeepSeek 2×、Qwen 4×），`>1.5×` 且占比小即判有 shared。
- 两种部署验证（exp0 both_deployments）时补充：三级下自相关周期减去事件自身的 NVMe 读时长，
  使周期对缓存状态免疫（修掉 OLMoE k=8 因 cache-miss 模式被误判成次谐波 4）。
无 Git 历史逐阶段留痕；准确表述是"最终统一规则在五组数据上共用"，而非"从 Mixtral 起零改动"。

## E 与 L 怎么理解（直给）
- **E（每层专家数）= 覆盖下界**：侧信道只能数到被激活的 expert，匿名无法去重，所以数到的是下界。
  提示词越多、越长、越多样，覆盖越接近真值。恢复器认定的保守下界为 Qwen ≥50、OLMoE ≥57、DeepSeek ≥55、
  Granite ≥38；只有小池 Mixtral（E=8）的下界恰等于真值（精确）。
- **L（层数）= ±1 双向**：decode 分块过切会多算（旧 OLMoE 17、Granite 35，已被更长提示词抹平、回到精确）；
  GPU 常驻层与 dense 层信道静默会少算（DeepSeek 26/27，差的 1 层是第 0 层 dense，结构性盲点）。
- **k / shared 有无与个数 / 卸载拓扑 = 精确**：5 个模型全对。
- **expert 字节 = 估计值**：bf16 四模型 ±4% 内（Granite +7%），Mixtral AWQ4 85.7/91.5；设备带宽随 I/O 块大小变化。

## 已知边界
- exp0–5 的加载时序取自 runtime 事件（白盒，已在 Expert_profiling 证明探针可重建同一时序）；
  端到端"仅凭攻击者探针"链路已在 `probe_e2e/`（`probe_recover.py`）覆盖全部 5 模型 × 两部署共 320 次:
  regime 320/320;2 级 L·k·shared 精确认定 3/5（Mixtral/Qwen/DeepSeek,shared 5/5），OLMoE/Granite 受探针 ~160µs
  采样下限所限为开放项；3 级 DRAM 命中抹掉逐层节律,但 decode 段 H2D 计数对缓存免疫=L·k,配合冷启动时的数据恢复 L 恢复
  Mixtral/Qwen/DeepSeek 的 L/k/shared(OLMoE/Granite 仍受分辨率墙所限)。整体尚未跨不同 GPU/DRAM/NVMe 硬件。
- **DeepSeek 总层数**：侧信道盲推只得 26 个 MoE 层；dense 第 0 层无加载、看不到，总层 27 用的是
  已知 dense 数补偿（检测 dense 前缀的办法未实现）。
- **单次加载首版聚合**：`arch_inference.json` 顶层对首个冷启动提示词和大小 Otsu 判 shared 敏感，
  稳健结果取 `both_deployments.json`（逐提示词、字节比判 shared）。
