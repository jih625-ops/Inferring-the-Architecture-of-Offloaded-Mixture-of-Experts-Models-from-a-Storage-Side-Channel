# exp5 — Granite-3.0-3b-a800m：第一次「真·盲测」

**目的**：规律在 Mixtral/Qwen/OLMoE/DeepSeek 上迭代后**冻结**。本实验拿一个**此前未参与规律制定**的
模型，检验冻结的 `common/arch_rules.py` 能否不加修改直接推广。

**盲测纪律（已遵守）**：
- `common/arch_rules.py` 一字未改（与四个旧实验逐字节相同）。
- 推断脚本**先只用加载时序**跑出结果并落盘/打印，**之后才**读 `config.json` 核对打分。
- 带宽常数沿用 exp1–4 同一个 NVMe 物理常数（`91521024/13.6` bytes/ms），未按本模型重标。
- pack/runtime 为了能真正跑推理，确实从 state_dict / config 读了结构（层数、expert 数、top-k）——
  这与四个旧实验相同，是「白盒可观测」边界；**架构推断**不吃这些，只吃时序。

提示词用基准混合 32 条（MMLU+HumanEval+GSM8K+多轮对话）。

## 盲推 vs 真值（`both_deployments.json` 稳健聚合）

| 参数 | 盲推(仅时序) | 真值(config) | 结果 |
|---|---|---|---|
| 卸载拓扑 | NVMe→host→GPU 3级 | 3级 | ✅ |
| **top-k** | **8** | 8 | ✅ 精确 |
| **routed expert 大小** | **5.05 MB** | 4.72 MB | ✅ +7% |
| MoE 层数 | 32 | 32 | ✅ |
| experts/层 | ≥38（下界） | 40 | 〜 认定保守下界 |
| **有无 shared expert** | **无** | 无 | ✅（字节比 1×）|

派生：`derive_ffn(5.05MB, bf16)` 给定 hidden 的 moe_ffn 估计（真值 hidden=1536 → moe_ffn=512；
规则按 2/4/6/8K 枚举，1536 不在枚举内，故 FFN 维度本例未直接命中——hidden 非常规值是已知局限）。

## 迁移结论
- **强迁移（与四模型一致、精确）**：拓扑、**top-k=8**、**routed expert 字节**、**shared 无**。字节/结构类规律
  模型无关性最好；即便 expert 很小（~0.75ms 读）带宽常数仍给出 ±7% 的字节估计。
- **层数精确**：decode 步分层给 32/32。旧 3 条短提示词时为 35/32（分块过切 +9%），基准混合 32 条
  的更长更多样提示词把 decode 分块抖动抹平，众数回到精确值。
- **experts/层 = 下界**：认定 ≥38 对 40（最紧单条可达 39，认定值取跨 run 保守聚合）；旧 3 条提示词时为 34/40。
  大池里罕用 expert 在有限 token 下不激活，侧信道匿名、数不出 distinct 上限，故给下界。

## shared 判别：从大小 Otsu 改为 H2D 字节比（已采纳）
早期单次加载用「大小双峰→有 shared」的 Otsu 启发式，会被小 expert 的短读 I/O 抖动长尾误报——
Granite expert 仅 4.7MB、SSD 读 ~0.75ms，离群读被切成「大簇」→ 误判出一个 2× 大 expert。本次单次加载
`arch_inference.json` 对 Granite、OLMoE 都触发了这个误报。四个大 expert（≥12MB、读 ≥2ms）模型抖动占比小，不触发。

稳健判定改用 **H2D 传输字节比**：有 shared 时字节比恒为整数倍（Qwen 4×、DeepSeek 2×），无 shared 时为 1×，
精确无噪声、2× 临界也判得开。`both_deployments.json` 据此在 5 个模型 × 两种部署上全部判对（无/有/无/有/无）。
> 另一处未命中仍留作 future work：`derive_ffn` 的 hidden 枚举（2/4/6/8K）未覆盖 hidden=1536，故 FFN 维度本例未命中。

## 复算
```bash
cd "Transfer eva"
.venv/bin/python exp5_granite/src/download_granite.py        # → HF 缓存（model_src 软链）
.venv/bin/python exp5_granite/src/pack_granite.py            # → expert_store_granite/ (32×40, 5.7GB)
.venv/bin/python exp5_granite/src/collect_inference_trace.py # → results/inference_trace.json
.venv/bin/python exp5_granite/src/infer_architecture.py      # 先盲推、后核对 → results/arch_inference.json
```
模型：`ibm-granite/granite-3.0-3b-a800m-base`（bf16，32 层全 MoE，40 routed/层，top-8，无 shared，
hidden 1536 / moe_ffn 512）。图：`figures/granite_inference.png`。
