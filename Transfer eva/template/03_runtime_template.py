#!/usr/bin/env python3
"""模板·第3步：为目标模型移植 offload runtime。

参考 common/mixtral_infra/mixtral_runtime.py 和各 expN/src/*_runtime.py。
不同模型的专家数 / top-k / 是否有 shared / 注意力类型(MHA/MLA) / 是否有 dense 前缀层 都不同，
但对外必须暴露第4步采集所需的同一套接口：

class YourOffloadRuntime:
    def __init__(self, project_root, gpu_capacity_per_layer=1): ...
        # gpu_capacity_per_layer 小 → 更多未命中 → 更多可观测加载（采集时设 1）
    tokenizer                      # HF tokenizer
    def run_ids(self, input_ids, output_tokens, record_oracle=True) -> dict:
        return {
            "events": [                       # 按时间顺序的加载事件
                {"source": "nvme",            # 只保留真正触发 NVMe 读的加载
                 "layer": L, "expert_id": e,  # ← record_oracle 记录的真值标签（第5步不许用）
                 "nvme_read_start_ns": ..., "nvme_read_end_ns": ...,
                 "h2d_start_ns": ...,        "h2d_end_ns": ...,
                 "ready_ns": ...,            "phase": "prefill|decode"},
                ...
            ],
            "prefill_end_ns": int,            # prefill 结束时刻（分 prefill/decode）
            "step_end_ns": [int, ...],        # 每个 decode token 发射时刻（无 shared 时按步数层）
        }

关键：
  - expert 权重从第2步的 expert_store 按 layout.json 的 (path,bytes) 冷加载（mmap/pread），
    产生可观测的 NVMe 读窗口 → H2D 窗口
  - 有 shared expert 的模型：shared 每层 always-on 加载一次（第5步当 per-layer 信标）
"""
# TODO: 按目标模型实现。本文件仅为接口契约说明，复制为 your_runtime.py 后填充。
