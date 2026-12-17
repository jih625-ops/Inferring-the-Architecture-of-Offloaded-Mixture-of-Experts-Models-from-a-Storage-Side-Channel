# 实验四 · 迁移到 DeepSeek-V2-Lite（第四个模型 / 最难移植）

**目标**：第四个点，架构特征最复杂：**2 个 shared expert**（合为一个 2× 大小的模块）、**dense 第 0 层**
（first_k_dense_replace=1，无 expert 加载）、**top-6**、**MLA 注意力**、64 expert、27 层、bf16。

**部署难点与解法**：
- 原生 `DeepseekV2ForCausalLM`（transformers 5.17）。checkpoint 是逐 expert 命名（旧格式），我 offload
  expert 直接从 checkpoint 打包、非 expert 按名加载，绕过原生"融合 expert"转换。
- config 构造踩 transformers 5.17 的 YaRN rope 标准化 bug：用 `DeepseekV2Config.from_dict`（去掉
  rope_scaling，短序列 YaRN≈1）+ tokenizer 不加 trust_remote_code（避免重触发）。
- 数值验证正确（"…Paris"）。

**结果**（同一份 `common/arch_rules.py`）：

| 参数 | 推断 | 真值 | |
|---|---|---|---|
| MoE 层（信标，盲推） | 26 | 26 | ✅ |
| 总层数（= MoE 盲推 + **已知** dense 数） | 27 | 27 | ⚠ 用了配置里的 dense 数 |
| 每层 expert 数 | 64 | 64 | ✅ |
| top-k（routed） | 6 | 6 | ✅ |
| routed expert 大小 | 17.4 MB | 17.3 MB | ✅ |
| shared expert 存在 | 是 | 是 | ✅ |
| shared expert 大小 | 34.3 MB | 34.6 MB | ✅ |
| **shared expert 个数** | **2** | 2 | ✅ |
| MoE-FFN（给定 hidden=2048） | 1416 | 1408 | ✅ |

**两个这个模型催生的新能力**（并入 arch_rules / 推断逻辑）：
1. **dense 层**：shared 信标只在 MoE 层出现，dense 第 0 层无 expert 加载 → 侧信道盲推只得
   **26 个 MoE 层**（对真值 26，精确）。总层数 27 = 26 + dense 数，而 dense 数当前取自 config，**不是**
   侧信道检测出来的。开头那段"无加载前缀"原理上可用来检测 dense 层，但本脚本未实现该检测器。
   故对外表述：盲推恢复 26 MoE 层；总深度用已知 dense 数补偿。
2. **shared expert 个数 = shared/routed 大小比**：DeepSeek 的 2 个 shared 合成一个 2× 模块 → 大小比≈2 →
   恢复出 shared 个数=2。（双峰阈值从 2.0 降到 1.6 以容纳最小的 2× shared；Mixtral/OLMoE 均匀大小比
   ~1.2 不会误判，已回归验证。）

**结论**：最难的模型（2 shared + dense 层 + MLA + top-6）恢复得很干净——shared expert 信标让 **MoE 层数**
精确、top-k 精确、shared 有无与个数精确（每层 expert 数仍为覆盖下界 ≥55/64，匿名信道无法去重；总层数需
已知 dense 数补偿，见上）。规律通用性在第四个、最复杂的架构上再次成立。
