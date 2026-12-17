"""Mixtral AWQ 卸载运行时：GPU / 页锁定主机内存 / O_DIRECT NVMe 三层按需加载 expert 权重。

这是整套实验的"受害方"(victim)——探针测的就是它搬权重时产生的 PCIe/NVMe 活动。

设计要点：
- 只有 expert 权重是动态卸载的；tokenizer、router、注意力、归一化、生成路径全部沿用标准
  Transformers Mixtral，保证数值行为和官方实现一致（实验 2 已逐 token 验证 logit 最大差 0.00）。
- 每层 8 个 expert 的权重主副本放在 NVMe，推理时按需经 staging 缓冲搬进 GPU；GPU 每层只留少数
  槽位做 LRU 缓存（主实验 2 槽）。
- AWQ 的 4-bit 量化权重在推理时才用 PyTorch 解包：会增加计算量，但保留了 checkpoint 原始的量化
  数值，也保留了"按打包后的 expert 文件整块搬运"这一可被探针观测的行为。

三层来源：gpu（已在显存，命中）/ host（在主机内存缓存）/ nvme（主副本，需从 SSD 读）。
"""
from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
from time import perf_counter_ns

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F
from transformers import MixtralConfig, MixtralForCausalLM, AutoTokenizer

from awq import dequantize_gemm, packed_view


class OffloadedExperts(nn.Module):
    """替换掉某一层原本的 8 个 expert：推理时按需从三层存储把被选中的 expert 搬进 GPU 再计算。"""

    def __init__(self, runtime: "MixtralOffloadRuntime", layer: int):
        super().__init__()
        object.__setattr__(self, "runtime", runtime)  # 持有运行时引用但不注册为子模块
        self.layer = layer
        self.layout = runtime.layout["tensors"]        # 打包后每个 expert 文件内各张量的偏移/形状
        self.file_bytes = runtime.layout["file_bytes"] # 一个 expert 文件的字节数（约 87 MiB）
        # 本层 8 个 expert 在 NVMe 上的文件路径（权重主副本）。
        self.paths = [runtime.store / f"layer_{layer:02d}" / f"expert_{e:02d}.bin"
                      for e in range(8)]
        for path in self.paths:
            if path.stat().st_size != self.file_bytes:
                raise ValueError(f"Missing or incorrect expert: {path}")
        # GPU 槽位：预分配 gpu_capacity_per_layer 块显存，每块能放一个 expert（主实验 2 块）。
        self.slots = [torch.empty(self.file_bytes, dtype=torch.uint8, device="cuda")
                      for _ in range(runtime.gpu_capacity_per_layer)]
        # LRU 缓存目录：gpu_entries 记录 expert_id→槽位号，host_entries 记录在主机内存里的 expert。
        # OrderedDict 用插入顺序实现 LRU：命中时移到末尾，淘汰时弹出最旧的（头部）。
        self.gpu_entries: OrderedDict[int, int] = OrderedDict()
        self.host_entries: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.invocation = 0  # 本层被调用的次数（= 第几个生成步），用于真值记录

    def reset(self, *, gpu: bool = True, host: bool = True) -> None:
        # 清空缓存，制造"冷启动"状态——每条 prompt 采集前都 reset，保证搬运量不受上一条残留影响。
        if gpu:
            self.gpu_entries.clear()
        if host:
            self.host_entries.clear()
        self.invocation = 0

    def _host_data(self, expert_id: int):
        # 拿到某个 expert 在主机侧的原始字节，并返回来源（host 命中 / nvme 读）与 NVMe 读的起止时刻。
        if expert_id in self.host_entries:
            # 主机内存缓存命中：移到末尾（LRU），无需读盘。
            raw = self.host_entries.pop(expert_id)
            self.host_entries[expert_id] = raw
            return raw, "host", None, None
        # 未命中 → 从 NVMe 读主副本。O_DIRECT 直接读进运行时预分配的、页对齐的 pinned staging 缓冲，
        # 对应真实卸载系统里固定的 bounce buffer。这次读就是 NVMe 探针能感知到的那段 SSD 活动。
        staging = self.runtime.staging
        fd = os.open(self.paths[expert_id], os.O_RDONLY | os.O_DIRECT)
        start = perf_counter_ns()                               # NVMe 读开始（真值计时）
        try:
            count = os.preadv(fd, [self.runtime.staging_view], 0)
            end = perf_counter_ns()                             # NVMe 读结束
            if count != self.file_bytes:
                raise OSError(f"Short O_DIRECT read {count}/{self.file_bytes}")
        finally:
            os.close(fd)
        raw = staging
        # 若开了主机内存层（host_capacity>0），把这份数据留一份在主机内存做二级缓存，满了按 LRU 淘汰。
        # 主实验 host_capacity=0，即不设主机层，未命中一律回到 NVMe（搬运更频繁，信号更强）。
        if self.runtime.host_capacity_per_layer:
            raw = torch.empty_like(staging, pin_memory=True)
            raw.copy_(staging)
            self.host_entries[expert_id] = raw
            while len(self.host_entries) > self.runtime.host_capacity_per_layer:
                self.host_entries.popitem(last=False)
        return raw, "nvme", start, end

    def get(self, expert_id: int, *, prefetch: bool = False) -> torch.Tensor:
        # 取出某个 expert 的 GPU 副本；缺失则搬进来。这里是搬运行为（即探针信号来源）的核心。
        access_ns = perf_counter_ns()
        if expert_id in self.gpu_entries:
            # GPU 命中：已在显存，只更新 LRU 顺序，不产生任何总线搬运。
            slot_id = self.gpu_entries.pop(expert_id)
            self.gpu_entries[expert_id] = slot_id
            source, evicted = "gpu", None
            read_start = read_end = copy_start = copy_end = None
        else:
            # GPU 缺失：先挑一个槽位——有空位用空位，否则按 LRU 淘汰最旧的 expert。
            if len(self.gpu_entries) < len(self.slots):
                used = set(self.gpu_entries.values())
                slot_id = next(i for i in range(len(self.slots)) if i not in used)
                evicted = None
            else:
                evicted, slot_id = self.gpu_entries.popitem(last=False)  # 淘汰项，真值里记下来
            # 从主机侧拿数据（host 命中或 NVMe 读），再做 H2D 拷贝搬进 GPU 槽位。
            raw, source, read_start, read_end = self._host_data(expert_id)
            copy_start = perf_counter_ns()                       # H2D 拷贝开始（PCIe 探针感知的那段）
            self.slots[slot_id].copy_(raw, non_blocking=True)
            torch.cuda.synchronize()
            copy_end = perf_counter_ns()                         # H2D 拷贝结束
            self.gpu_entries[expert_id] = slot_id
            self.runtime.h2d_bytes += self.file_bytes            # 累计 H2D 字节数（真值账本）
            self.runtime.misses += 1                             # 一次 GPU 未命中
            if source == "nvme":
                self.runtime.nvme_bytes += self.file_bytes       # 累计 NVMe 读字节数
        if source == "gpu":
            self.runtime.hits += 1
        # 若开启真值记录，把这次加载的完整信息写进 events（只进 oracle_truth，攻击者看不到）。
        if self.runtime.record_oracle:
            self.runtime.events.append({
                "layer": self.layer, "invocation": self.invocation,
                "phase": self.runtime.phase, "expert_id": expert_id,
                "source": source, "evicted": evicted, "prefetch": prefetch,
                "nvme_bytes": self.file_bytes if source == "nvme" else 0,
                "h2d_bytes": self.file_bytes if source != "gpu" else 0,
                "nvme_read_start_ns": read_start, "nvme_read_end_ns": read_end,
                "h2d_start_ns": copy_start, "h2d_end_ns": copy_end,
                "access_ns": access_ns, "ready_ns": perf_counter_ns(),
            })
        return self.slots[slot_id]

    def _linear(self, x: torch.Tensor, raw: torch.Tensor, projection: str) -> torch.Tensor:
        # 从打包的原始字节里切出某个投影（w1/w2/w3）的量化张量，解包成浮点权重做一次线性层。
        # 解包在推理时进行，保留了 checkpoint 原始量化值。
        qweight = packed_view(raw, self.layout, projection + ".qweight")
        qzeros = packed_view(raw, self.layout, projection + ".qzeros")
        scales = packed_view(raw, self.layout, projection + ".scales")
        weight = dequantize_gemm(qweight, qzeros, scales).to(x.dtype)
        output = F.linear(x, weight)
        del weight  # 用完立刻释放，解包后的权重很大
        return output

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        # 本层 MoE 前向：router 已给出每个 token 的 top-2 expert，这里负责把被选中的 expert 搬进来并计算。
        self.invocation += 1
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            # mask[expert] 标出哪些 token 选了该 expert；selected 是本次被选中的 expert 去重列表。
            mask = F.one_hot(top_k_index, num_classes=8).permute(2, 1, 0)
            selected = (mask.sum(dim=(-1, -2)) > 0).nonzero().flatten().tolist()
        if self.runtime.record_oracle:
            # 真值：记录本层本步的路由（每个 token 选了哪两个 expert、各 expert 分到多少 token）。
            self.runtime.routing.append({
                "layer": self.layer, "invocation": self.invocation,
                "phase": self.runtime.phase,
                "top2": top_k_index.detach().cpu().tolist(),
                "expert_token_counts": torch.bincount(top_k_index.flatten(), minlength=8).cpu().tolist(),
            })
        for index, expert_id in enumerate(selected):
            raw = self.get(int(expert_id))  # 搬入（或命中）当前 expert —— 搬运发生在这里
            # 可选的"路由引导预取"：提前把下一个要用的 expert 搬进来。主实验 prefetch_depth=0，不预取。
            if self.runtime.prefetch_depth and index + 1 < len(selected):
                next_id = int(selected[index + 1])
                if next_id not in self.gpu_entries:
                    self.get(next_id, prefetch=True)
            # 取出选了该 expert 的 token，做标准的 Mixtral expert 前向：w1 gate、w3 up、SiLU、w2 down。
            top_k_pos, token_idx = torch.where(mask[expert_id])
            x = hidden_states[token_idx]
            gate = self._linear(x, raw, "w1")
            up = self._linear(x, raw, "w3")
            activated = F.silu(gate) * up
            del gate, up
            down = self._linear(activated, raw, "w2")
            # 按 router 权重加权，累加回对应 token 的输出位置。
            weighted = down * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, weighted.to(final.dtype))
        return final


class MixtralOffloadRuntime:
    """搭起整个受害方模型：加载非 expert 权重到 GPU，把每层 expert 换成按需卸载版 OffloadedExperts。"""

    def __init__(self, root: Path, *, gpu_capacity_per_layer: int = 2,
                 host_capacity_per_layer: int = 0, prefetch_depth: int = 0):
        # 缓存容量是实验的关键旋钮：gpu_capacity 越小搬运越频繁、信号越强（实验 7 的缓存反事实）。
        self.root = Path(root)
        self.store = self.root / "artifacts/expert_store"        # 打包后的 expert 文件（NVMe 主副本）
        self.source = self.root / "artifacts/source_weights"     # 原始 AWQ checkpoint（含非 expert 权重）
        self.metadata = self.root / "artifacts/source_metadata"  # config / tokenizer 等
        self.layout = json.loads((self.store / "expert_layout.json").read_text())
        # 预分配一块页锁定（pinned）的 staging 缓冲：所有 NVMe 读都先落到这里，再 H2D 搬到 GPU。
        self.staging = torch.empty(self.layout["file_bytes"], dtype=torch.uint8, pin_memory=True)
        if self.staging.data_ptr() % 4096:                       # O_DIRECT 要求页对齐
            raise RuntimeError("Pinned staging buffer is not page aligned for O_DIRECT")
        self.staging_view = memoryview(self.staging.numpy())
        self.gpu_capacity_per_layer = gpu_capacity_per_layer
        self.host_capacity_per_layer = host_capacity_per_layer
        self.prefetch_depth = prefetch_depth
        # 参数合法性检查（容量不能超过每层 8 个 expert；预取最多 1 个且需至少 2 个 GPU 槽）。
        if not 1 <= gpu_capacity_per_layer <= 8 or not 0 <= host_capacity_per_layer <= 8:
            raise ValueError("Cache capacities must be within the eight experts per layer")
        if prefetch_depth not in (0, 1):
            raise ValueError("Only zero or one expert of router-guided staging is supported")
        if prefetch_depth and gpu_capacity_per_layer < 2:
            raise ValueError("Staging one future expert requires at least two GPU slots per layer")
        # 从 config 构建模型结构（去掉 quantization_config，因为 expert 由我们自己解包）。
        config_data = json.loads((self.metadata / "config.json").read_text())
        config_data.pop("quantization_config", None)
        self.config = MixtralConfig(**config_data)
        self.tokenizer = AutoTokenizer.from_pretrained(self.metadata)
        # 运行时状态：record_oracle 控制是否记真值；phase 标记当前在 prefill 还是 decode；
        # events/routing 是真值日志；后面几个是字节/命中数账本。
        self.record_oracle = False
        self.phase = "prefill"
        self.events: list[dict] = []
        self.routing: list[dict] = []
        self.h2d_bytes = self.nvme_bytes = self.hits = self.misses = 0
        # 先在 meta 设备上建空壳模型（不占显存），再把 expert 模块清空、后面单独替换。
        with torch.device("meta"):
            model = MixtralForCausalLM(self.config)
        for layer in model.model.layers:
            layer.mlp.experts = nn.Identity()
        # 用 BF16 计算：某个公开 AWQ expert 的 scale 异常大，FP16 会溢出成非有限值，BF16 能保持有限。
        # 这是计算精度选择，不改变磁盘上的量化张量或搬运字节数。
        model.bfloat16()
        model.to_empty(device="cuda")
        # to_empty() 不会恢复非持久的 RoPE 缓冲，且 half() 会把逆频率留在 FP16，这里手动用正确精度重建。
        rotary = model.model.rotary_emb
        inv_freq, _ = rotary.compute_default_rope_parameters(self.config)
        inv_freq = inv_freq.to("cuda")
        rotary.inv_freq = nn.Buffer(inv_freq, persistent=False)
        rotary.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)
        # 加载所有非 expert 权重（注意力、router、归一化、embedding 等）常驻 GPU。
        self._load_nonexperts(model)
        # 把每一层的 expert 换成按需卸载版。
        self.experts = []
        for layer_id, layer in enumerate(model.model.layers):
            expert = OffloadedExperts(self, layer_id)
            layer.mlp.experts = expert
            self.experts.append(expert)
        self.model = model.eval()

    def _load_nonexperts(self, model: MixtralForCausalLM) -> None:
        # 从原始 safetensors 分片里把所有非 expert 权重读进来、解包后拷到 GPU；expert 张量跳过（它们走卸载）。
        index = json.loads((self.metadata / "model.safetensors.index.json").read_text())["weight_map"]
        shards = sorted(set(index.values()))
        loaded = set()
        with torch.no_grad():
            for shard in shards:
                path = self.source / shard
                if not path.exists():
                    raise FileNotFoundError(path)
                with safe_open(path, framework="pt", device="cpu") as checkpoint:
                    for name, location in index.items():
                        if location != shard or ".experts." in name:
                            continue  # expert 权重不在这里加载
                        mapped = name.replace(".block_sparse_moe.", ".mlp.")
                        if name.endswith(".qweight"):
                            # 非 expert 里的量化层：取 qweight/qzeros/scales 解包成浮点权重再拷进去。
                            base = name[:-8]
                            qweight = checkpoint.get_tensor(name).to("cuda")
                            qzeros = checkpoint.get_tensor(base + ".qzeros").to("cuda")
                            scales = checkpoint.get_tensor(base + ".scales").to("cuda")
                            weight = dequantize_gemm(qweight, qzeros, scales)
                            mapped = mapped[:-8] + ".weight"
                            model.get_parameter(mapped).copy_(weight)
                            loaded.add(mapped)
                            del qweight, qzeros, scales, weight
                        elif name.endswith((".qzeros", ".scales")):
                            continue
                        else:
                            tensor = checkpoint.get_tensor(name).to("cuda")
                            model.get_parameter(mapped).copy_(tensor)
                            loaded.add(mapped)
                            del tensor
                print(f"loaded nonexperts from {shard}", flush=True)
        expected = {name for name, _ in model.named_parameters() if ".experts." not in name}
        if loaded != expected:
            raise RuntimeError(f"Nonexpert checkpoint mismatch: missing {sorted(expected - loaded)}, "
                               f"extra {sorted(loaded - expected)}")

    def reset(self, *, gpu: bool = True, host: bool = True) -> None:
        # 清空所有层的缓存，回到冷启动。采集每条 prompt 前都调用，保证搬运量干净可比。
        for expert in self.experts:
            expert.reset(gpu=gpu, host=host)

    def run_ids(self, input_ids: torch.Tensor, *, output_tokens: int = 2,
                record_oracle: bool = False) -> dict:
        # 跑一次完整推理：贪心解码 output_tokens 个 token（主实验 8 个），同时记录计时与真值。
        # DualProbe.run 把这个调用夹在两路探针的采样窗口中间。
        self.events = []
        self.routing = []
        self.record_oracle = record_oracle
        self.h2d_bytes = self.nvme_bytes = self.hits = self.misses = 0
        generated = []
        current = input_ids.to("cuda")
        cache = None
        prefill_end = None
        step_end = []                     # 每个生成步结束的时刻，用于切 prefill/decode 和逐步分析
        torch.cuda.synchronize()
        start = perf_counter_ns()         # 推理开始时刻（和探针时间轴对齐的基准）
        with torch.inference_mode():
            for step in range(output_tokens):
                # 第 0 步是 prefill（一次读完整个输入，几乎每层 8 个 expert 全加载）；之后是 decode（逐 token）。
                self.phase = "prefill" if step == 0 else "decode"
                result = self.model(input_ids=current, past_key_values=cache,
                                    use_cache=True, logits_to_keep=1)
                if not torch.isfinite(result.logits).all():      # BF16 下仍非有限则属于异常
                    raise FloatingPointError(f"Non-finite Mixtral logits at generation step {step}")
                token = result.logits[:, -1].argmax(dim=-1, keepdim=True)  # 贪心取 argmax
                generated.append(int(token.item()))
                torch.cuda.synchronize()
                step_end.append(perf_counter_ns())  # 本步结束打点
                if step == 0:
                    prefill_end = step_end[0]        # prefill 与 decode 的分界
                current = token                      # 把生成的 token 作为下一步输入
                cache = result.past_key_values
        torch.cuda.synchronize()
        end = perf_counter_ns()           # 推理结束时刻
        self.record_oracle = False
        # 返回受害方真值：生成结果、总时长、各阶段边界时刻、命中/未命中数、搬运字节数，以及（可选）
        # 逐事件 events 和逐步 routing。这份数据只进 oracle_truth.jsonl，攻击者分类器看不到。
        return {"generated_ids": generated, "duration_ms": (end - start) / 1e6,
                "start_ns": start, "prefill_end_ns": prefill_end, "end_ns": end,
                "step_end_ns": step_end,
                "gpu_hits": self.hits, "gpu_misses": self.misses,
                "h2d_bytes": self.h2d_bytes, "nvme_bytes": self.nvme_bytes,
                "events": self.events if record_oracle else None,
                "routing": self.routing if record_oracle else None}
