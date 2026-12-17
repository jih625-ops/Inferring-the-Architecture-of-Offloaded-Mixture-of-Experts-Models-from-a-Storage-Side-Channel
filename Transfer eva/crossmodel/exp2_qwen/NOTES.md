# 实验二 / Phase B · 迁移到 Qwen1.5-MoE-A2.7B

**目标**：把 Phase A 在 Mixtral 上总结的规律（`common/arch_rules.py`，最终统一版）用到一个架构差异很大的
MoE 上，盲恢复其架构，验证"规律可迁移"。Qwen1.5-MoE 与 Mixtral 差异：60 vs 8 expert、top-4 vs top-2、
**有 shared expert** vs 无、bf16 vs AWQ4、24 vs 32 层。

**部署**（把 Mixtral 专用卸载 runtime 移植到 Qwen2Moe）：
```bash
.venv/bin/python exp2_qwen/src/download_qwen.py <dst>     # 下载 bf16 权重 (~27GB)
.venv/bin/python exp2_qwen/src/pack_qwen.py              # 重排 60 routed + shared expert 到 NVMe
.venv/bin/python exp2_qwen/src/collect_inference_trace.py # 真实推理采加载时序
.venv/bin/python exp2_qwen/src/infer_architecture.py     # 盲用 arch_rules 推断 + 核对
```
- `qwen_runtime.py`：镜像 Mixtral 三级卸载，bf16 无量化；router/shared_gate 常驻 GPU，61 个 expert 卸载到 NVMe。
  数值正确性已验证（"The capital of France is … Paris"）。
- 设备带宽沿用 exp1 在**同一块 NVMe** 上标定的常数，不使用任何 Qwen 数据 → 真正盲测。

**结果**（盲推断 vs config ground truth）：

| 架构参数 | 推断 | 真值 | |
|---|---|---|---|
| 层数 | 24 | 24 | ✅ |
| 每层 expert 数 | ≥50（下界） | 60 | ~ 匿名信道只报下界 |
| top-k | 4 | 4 | ✅ |
| routed expert 大小 | 17.4 MB | 17.3 MB | ✅ |
| **shared expert 存在** | **是** | 是 | ✅ |
| shared expert 大小 | 66.2 MB | 69.2 MB | ✅ ~4% |
| 卸载拓扑 | NVMe→host→GPU | ✓ | ✅ |
| MoE-FFN（给定 hidden=2048） | 1413 | 1408 | ✅ ~0.4% |
| shared-FFN（给定 hidden=2048） | 5387 | 5632 | ✅ ~4% |

**关键迁移洞察**：
- **同一份（最终统一的）`arch_rules` 代码**盲恢复了两个差异巨大的架构 → 规律模型无关、可迁移。
  （注：无 shared 的 decode 分层、双峰阈值等是后续在 OLMoE/DeepSeek 上补充完善的；最终统一版四实验共用。）
- **shared expert 的侧信道签名**：加载时长直方图出现**第二个更大的模**（9.5ms vs 2.4ms）→ 检测到共享 expert；
  且它 always-on，每层 prefill 恰加载一次 → 成为**per-layer 信标**，直接精确数出层数（24）并定界每层。
  这是 Phase A 规律清单里预判到的签名，在 Qwen 上得到验证。
- **expert 字节大小偏低 ~5-8%**：设备带宽用大块顺序读标定，Qwen 的小块读(17MB)有效带宽略低。架构**计数**
  （层/expert/top-k/shared）精确，字节大小 ±10%（可用独立的小块读基准消除）。
