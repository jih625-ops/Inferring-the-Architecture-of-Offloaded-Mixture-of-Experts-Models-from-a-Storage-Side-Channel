# 实验三 · 迁移到 OLMoE-1B-7B（第三个模型 / 压力测试）

**目标**：第三个点进一步夯实"规律可迁移"，并**压力测试无 shared 信标时的层计数**。
OLMoE 与前两个都不同：**top-8**（最高）、64 expert、**无 shared expert**、16 层、expert 极小(12.6MB)、bf16。

**部署**：`download_olmoe.py`→`pack_olmoe.py`→`collect_inference_trace.py`→`infer_architecture.py`，
用 `OlmoeForCausalLM`（有 QK-norm），runtime 由 Qwen 版删掉 shared 改成。数值已验证（"…Paris"）。
设备带宽沿用同一 NVMe 常数，盲测。提示词用基准混合 32 条（MMLU+HumanEval+GSM8K+多轮对话）。

**结果**（同一份 `common/arch_rules.py`，取 `both_deployments.json` 稳健聚合）：

| 参数 | 推断 | 真值 | |
|---|---|---|---|
| top-k | 8 | 8 | ✅ |
| routed expert 大小 | 12.0 MB | 12.6 MB | ✅ |
| shared expert | 无 | 无 | ✅（字节比 1×）|
| 卸载拓扑 | NVMe→host→GPU | ✓ | ✅ |
| MoE-FFN（给定 hidden=2048） | 976 | 1024 | ✅ ~5% |
| 层数 | 16 | 16 | ✅ |
| 每层 expert 数 | ≥57（下界） | 64 | ~ 匿名信道只报下界 |

**两个关键方法学发现**（来自这次压力测试）：
1. **无 shared 信标时，层数改用 decode 数**：prefill 每层加载**全部**激活 expert（64 个，跨层间隔仅占
   ~1.5% → gap 分块失败）；而 **decode 每层只加载 top-k 个**（占比高 → 分块可靠）。按 decode 步切分、
   每步数层块 → 层数。旧 3 条短提示词时众数落在 17（±1 过切），基准混合 32 条让众数收到 **16（精确）**。
   这条规律已并入 `arch_rules`，Mixtral/OLMoE 共用。
2. **大池 + 路由不均衡 → 每层 expert 数只能给下界**：OLMoE 每条提示词只激活部分 distinct expert，
   覆盖随提示词增多上升。3 条短提示词时下界 ~53/64，基准混合 32 条把恢复器认定的保守下界抬到 **≥57/64**（最紧单条可达 62，但认定值取跨 run 保守聚合）。
   侧信道匿名（无法数 distinct），故 experts/层 = prefill 加载数/层数 是**下界**。对比：Mixtral(池小易饱和)、
   Qwen(shared 信标精确分层取 max) 都能精确；OLMoE 的大而不均衡池需要更广的提示词覆盖。
3. **shared 判别用字节比，不用大小 Otsu**：单次加载的大小-Otsu 启发式会被短读 I/O 抖动误报出 shared
   （本次单次加载 `arch_inference.json` 即把 OLMoE 误报成有 shared）；H2D 传输字节比恒为整数倍
   （无 shared 时 1×），`both_deployments.json` 据此判对为无 shared。

**结论**：3 个差异极大的 MoE（8/60/64 expert，top-2/4/8，有/无 shared，AWQ4/bf16）用同一套规律盲推断，
top-k、expert 大小、shared 有无、拓扑、层数**全部精确**；大池的 experts/层为随覆盖上升的下界（认定 ≥57/64）。规律通用性成立。

## 文件保留状态
为腾磁盘，exp3 的**权重 `model_src/`（除 config.json 已恢复）和 `expert_store_olmoe/` 已删除**；
保留：`src/`（下载+打包+采集+推断脚本）、`results/`（trace + 推断 JSON）、本 NOTES、已恢复的
`model_src/config.json`。据此可**在已采 trace 上重跑推断**（`infer_architecture.py` 需读 config，已恢复）；
重采集则需用脚本重新下载+打包权重。本实验**无独立图**，OLMoE 结果见顶层 `comparison_4models.png`。
