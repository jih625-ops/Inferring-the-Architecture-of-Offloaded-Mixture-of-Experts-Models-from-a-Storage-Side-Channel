# 仅凭攻击者探针的 MoE 架构恢复 —— 结果

`probe_recover.py` 只读攻击者可见的两条探针轨迹(H2D 拷贝事件、NVMe 读事件),不读任何 oracle,
恢复 regime(2 级/3 级)、有无 shared expert、L / E下界 / k。不改 `../common/arch_rules.py`(白盒规律)。

运行:`../.venv/bin/python -I probe_recover.py`。

---

## 恢复结果(按两种部署分列)

架构是模型的固定属性;每个模型在每种部署下各 32 次 run,是对它的独立观测,这里给出**认定结果**
(L 由各 run 一致估计,k 与 shared 由跨 run 池化信号一次性认定)。**关键:纯探针的恢复与部署强相关**
——这与上一步"读 runtime 事件"的 crossmodel 恢复不同,后者对缓存免疫、两部署结果完全一致。

| 模型 | 真值 L / k / shared | 2 级认定 L / k / shared | 3 级认定 L / k / shared |
| --- | --- | --- | --- |
| Mixtral-8x7B | 32 / 2 / 无 | 32 / 2 / 无 ✅ | 32 / 2 / 无 ✅ |
| Qwen1.5-MoE-A2.7B | 24 / 4 / 有 | 24 / 4 / 有 ✅ | 24 / 4 / 有 ✅ |
| DeepSeek-V2-Lite | 26 / 6 / 有 | 26 / 6 / 有 ✅ | 26 / 6 / 有 ✅ |
| OLMoE-1B-7B | 16 / 8 / 无 | 14 / 2 / 无 ✗ | L·k 失准 ✗ |
| Granite-3.0-3B-A800M | 32 / 8 / 无 | 7 / 1 / 无 ✗ | L·k 失准 ✗ |

- regime 判别 2 级/3 级 **320/320** 全对 —— 攻击者总能先知道自己面对哪种部署。
- **2 级部署:** 每次加载都有响亮的 NVMe 读,层周期干净,Mixtral/Qwen/DeepSeek 的 L·k·shared 三项全中
  (**3/5**);OLMoE、Granite 的每 token 专家突发落在 ~160µs 采样墙以下、层周期不可解(见下),L·k 失准。
- **3 级部署(cache-immune 计数,规律见 Expert_profiling Exp02):** DRAM 命中吸收逐层节律、周期法失效,但
  **decode 段 H2D 计数对缓存免疫、= L·k**(Mixtral 62、Qwen 92、DeepSeek 165,真值 64/96/156),
  **prefill 段 H2D = L·E**。单条稳态轨迹只能给这两个乘积;**L 用的是冷启动时(缓存还空)那段数据** ——
  服务刚拉起、或每次 serverless 调用,缓存为空、每次加载都 miss、呈二级形态,二级周期法在那段数据上恢复 L。给定 L 后
  k = round(decode-H2D / ((T−1)·L))、E ≥ round(prefill-H2D / L)。据此 Mixtral/Qwen/DeepSeek 的 L、k 全部恢复;
  OLMoE、Granite 的 L·k 仍落在 H2D 分辨率墙下(55 vs 128、102 vs 256),与其二级同因。
- **shared 判定:** 按部署无关性以二级(冷启动)读数为准,3 级沿用 → **5/5** 全对。
- **E:** 3 级 E = prefill-H2D / L 为下界(prefill 仅在提示词路由到全部专家时才触及每个专家):
  Mixtral 8(精确)、Qwen ≥59、DeepSeek ≥50;E 的可靠下界另见 crossmodel(读 runtime 事件)。

---

## 两处使识别成立的信号处理

### 按 regime 选干净通道 + 解码层周期
解开 L 与 k 需要一个层周期。2 级(SSD→GPU)每次加载都有响亮、等间距的 NVMe 读,层边界留下周期性
间隙 → 解码区相邻加载间隙的自相关首峰 = **k + shared**,据此直接得 k,再由解码加载数 D ≈ L×(T−1)×period
反推 L。3 级 DRAM 命中吸收逐层节律(NVMe 只见随机未命中子集),层周期消失 → 改用 cache-immune 计数:
decode 段 H2D / (T−1) = L·k、prefill 段 H2D = L·E,配合冷启动时的数据恢复 L 拆出 k、E(规律见 Expert_profiling Exp02)。
一次加载 = 长 NVMe 读 + 紧随等字节的短 H2D 拷贝;2 级下据此由响亮的 NVMe 读合成被 PCIe 串扰淹没的
H2D 事件救回召回,并由两条时长各乘自标定带宽取均值压 size MAPE。

### 有原理的双峰 shared 判定
1D 高斯混合 BIC 判字节是否双峰,再加**结构约束**:always-on 共享专家每层恰加载一次,故其在加载里
的占比 ≈ 1/period = 1/(k+1)。接受带取 [0.4/p, 1.7/p],1/period 为推导量,不含测试模型信息。实测:

| 模型 | big_frac | 接受带 | 判定 | 真值 |
| --- | ---: | --- | --- | --- |
| Mixtral | 0.99 | [0.20, 0.85] | 拒绝(占比过高=单峰) | 无 ✅ |
| Qwen | 0.22 | [0.08, 0.34] | 接受 | 有 ✅ |
| DeepSeek | 0.22 | [0.057, 0.243] | 接受 | 有 ✅ |

该结构判据需要可解析的层周期才能定义"每层",故周期缺失的 OLMoE/Granite 回退到字节双峰的几何
判据(两者均判"无",与真值一致)。5 个模型 shared 全部正确。

跨同模型同部署的 32 次独立 run 解码区自相关**逐 lag 池化**(√N 提升信噪比),给出稳健的层周期,
k 与 shared 据此一次性认定(非逐 run 投票)。

---

## 物理边界(2/5 恢复不出的原因)

OLMoE(k=8,专家读 ~1.78ms)与 Granite(读 ~0.67ms ≈ 4× 采样周期,探针饱和把读时长拉长 ~6.8×)的
**单次加载边界在每个 run 里都低于 ~160µs 的 NVMe O_DIRECT 采样分辨率**,背靠背预取的加载被合并,
层周期不可解。池化只提升信噪比,造不出每个 run 里都缺失的节律。

这是一个确认性结论:这 2/5 不是算法问题,而是**传感器分辨率问题**——需要更细的探针(µs 级 PCIe/
内存总线竞争探针)或不同的采集硬件才能分辨这两个模型的加载边界。

---

## 产物
- `probe_recover.py` —— 恢复器(regime / 双峰 shared / 解码周期 + 池化 / 三级 cache-immune 计数)+ infer/score。
- `probe_recovery.json` —— 全模型恢复汇总。
- 各 `expN_*/probe_{predictions,evaluation}.json`、`summary.json`。
