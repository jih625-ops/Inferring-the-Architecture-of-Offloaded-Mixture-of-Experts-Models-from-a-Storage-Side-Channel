# 实验一 / Phase A · Mixtral 架构自证

**目标**：只凭真实推理的**侧信道可观测加载时序**（无 oracle 标签），恢复 Mixtral-8x7B 的架构，
与 config 核对，证明"可观测量 → 架构"的规律成立——这是 Phase B 迁移的前提。

**可观测量**：每次 expert 加载的 (NVMe 读窗口, H2D 窗口, 起止时刻)。在 expert_profiling 中已证明
NVMe/load 探针能可靠检测每次加载及其时长，故用 `run_ids` 的事件时间线作为"攻击者重建出的加载流"；
`(layer, expert_id)` 标签仅留作验证。

**运行**：
```bash
.venv/bin/python exp1_mixtral/src/collect_inference_trace.py   # 真实推理采 trace
.venv/bin/python exp1_mixtral/src/infer_architecture.py        # 盲推断 + 核对
```

**结果**（3 条 prompt，gpu_capacity=1 放大未命中）：

| 架构参数 | 推断 | 真值 | |
|---|---|---|---|
| 层数 | 32 | 32 | ✅ |
| 每层 expert 数 | 8 | 8 | ✅ |
| top-k | 2 | 2 | ✅ |
| expert 大小 | 85.7 MB | 91.5 MB | ✅ |
| 卸载拓扑 | NVMe→host→GPU 三级 | ✓ | ✅ |
| FFN（给定 hidden=4096） | 13480 | 14336 | ~ -6%（AWQ4 字节账） |

---

## 可迁移规律（Phase B 盲用这套，不得看目标 config）

| # | 可观测量 | → 架构参数 | 方法 |
|---|---|---|---|
| R1 | 每次加载 = NVMe 读窗口 **后接** H2D 窗口 | 卸载三级拓扑 NVMe→host→GPU | 检查 nvme_read 窗口在 h2d 窗口之前 |
| R2 | NVMe 读时长 × 设备带宽（带宽可独立基准测得） | expert 传输**字节大小** | 时长中位 × 标定带宽 |
| R3 | 加载时长的变异系数 (CV) | expert 大小是否**一致**（同构 expert） | CV<0.1 ⇒ 一致 |
| R4 | prefill 一次前向里，加载事件按"跨层空闲间隔"（层内小、跨层大，差 attention 计算）分块 | **层数** = 块数 | 间隔双峰谷值自动阈值分块 |
| R5 | prefill 每层块内 distinct 加载数（小 cache 下该层所有 expert 被换入） | **每层 expert 数** | 块大小众数 |
| R6 | decode 每步每层块内加载数 | **top-k** | 块大小众数 |
| R7 | expert 字节 + 量化位宽 + "MoE FFN=3 矩阵(gate/up/down)" 先验 | **FFN 维度**（给定 hidden） | 字节 = 3·hidden·ffn·(bits/8)·(1+元数据开销) 反解 |

**注意事项（迁移时要考虑）**：
- R4 依赖"层内 vs 跨层"的空闲间隔差（Mixtral ~11 vs ~17ms）。目标模型 expert 更小/计算更快时，
  这个差可能更小，阈值需重标或改用周期性检测。
- R5 要求小 cache + 足够多 token，使每层所有 expert 都被换入；否则只得到"至少 N 个 expert"。
- **shared expert**（Qwen 有）：每 token 必加载、且更大 → 时长直方图会出现**第二个模（大）**，
  且它在每层块内**恒定出现一次** → 正是"检测到共享 expert"的签名（Phase B 重点看这个）。
- R7 的量化位宽未知时，可由"字节大小 vs 常见位宽(4/8/16)落在合理维度"反推；bf16 部署则位宽=16。
