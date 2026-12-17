"""Mixtral-8x7B AWQ Offload Runtime: Three-tier on-demand expert weight loading.

Architecture:
  - Mixtral-8x7B MoE: 32 transformer layers, each with 8 expert FFN modules
  - Top-2 gating: router selects 2 of 8 experts per token per layer
  - AWQ 4-bit quantization: each expert ~87 MiB packed

Storage hierarchy (three-tier LRU cache):
  Tier 1: GPU VRAM   — fastest, limited capacity (default 2 experts/layer)
  Tier 2: Host DRAM  — page-locked pinned memory (optional, default 0)
  Tier 3: NVMe SSD   — primary storage, all 256 expert files (32 layers x 8)

Loading path (cache miss):
  NVMe SSD --[O_DIRECT read]--> pinned staging buffer --[H2D DMA]--> GPU VRAM

  The O_DIRECT read bypasses OS page cache, producing observable NVMe bus activity.
  The H2D copy uses PCIe DMA, producing observable PCIe bus contention.
  Both are targets for side-channel probing.

Non-expert weights (attention, router, normalization, embeddings) are loaded once
at initialization and remain resident on GPU throughout inference.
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
    """Per-layer expert manager: on-demand loading with three-tier LRU cache."""

    def __init__(self, runtime: "MixtralOffloadRuntime", layer: int):
        super().__init__()
        object.__setattr__(self, "runtime", runtime)
        self.layer = layer
        self.layout = runtime.layout["tensors"]
        self.file_bytes = runtime.layout["file_bytes"]  # ~87 MiB per expert

        # NVMe file paths: artifacts/expert_store/layer_XX/expert_YY.bin
        self.paths = [runtime.store / f"layer_{layer:02d}" / f"expert_{e:02d}.bin"
                      for e in range(8)]
        for path in self.paths:
            if path.stat().st_size != self.file_bytes:
                raise ValueError(f"Missing or incorrect expert: {path}")

        # Pre-allocated GPU slots (one per cached expert)
        self.slots = [torch.empty(self.file_bytes, dtype=torch.uint8, device="cuda")
                      for _ in range(runtime.gpu_capacity_per_layer)]

        # LRU caches: OrderedDict with most-recently-used at the end
        self.gpu_entries: OrderedDict[int, int] = OrderedDict()    # expert_id -> slot_id
        self.host_entries: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.invocation = 0

    def reset(self, *, gpu: bool = True, host: bool = True) -> None:
        """Clear caches to force cold-start loading (all reads from NVMe)."""
        if gpu:
            self.gpu_entries.clear()
        if host:
            self.host_entries.clear()
        self.invocation = 0

    def _host_data(self, expert_id: int):
        """Get expert bytes from host memory or NVMe. Returns (data, source, read_start_ns, read_end_ns)."""
        if expert_id in self.host_entries:
            raw = self.host_entries.pop(expert_id)
            self.host_entries[expert_id] = raw
            return raw, "host", None, None

        # Cache miss -> O_DIRECT read from NVMe
        staging = self.runtime.staging
        fd = os.open(self.paths[expert_id], os.O_RDONLY | os.O_DIRECT)
        start = perf_counter_ns()
        try:
            count = os.preadv(fd, [self.runtime.staging_view], 0)
            end = perf_counter_ns()
            if count != self.file_bytes:
                raise OSError(f"Short O_DIRECT read {count}/{self.file_bytes}")
        finally:
            os.close(fd)
        raw = staging

        if self.runtime.host_capacity_per_layer:
            raw = torch.empty_like(staging, pin_memory=True)
            raw.copy_(staging)
            self.host_entries[expert_id] = raw
            while len(self.host_entries) > self.runtime.host_capacity_per_layer:
                self.host_entries.popitem(last=False)
        return raw, "nvme", start, end

    def get(self, expert_id: int, *, prefetch: bool = False) -> torch.Tensor:
        """Load expert into GPU. On miss: NVMe read + H2D DMA copy."""
        access_ns = perf_counter_ns()
        if expert_id in self.gpu_entries:
            slot_id = self.gpu_entries.pop(expert_id)
            self.gpu_entries[expert_id] = slot_id
            source, evicted = "gpu", None
            read_start = read_end = copy_start = copy_end = None
        else:
            if len(self.gpu_entries) < len(self.slots):
                used = set(self.gpu_entries.values())
                slot_id = next(i for i in range(len(self.slots)) if i not in used)
                evicted = None
            else:
                evicted, slot_id = self.gpu_entries.popitem(last=False)

            raw, source, read_start, read_end = self._host_data(expert_id)
            copy_start = perf_counter_ns()
            self.slots[slot_id].copy_(raw, non_blocking=True)
            torch.cuda.synchronize()
            copy_end = perf_counter_ns()
            self.gpu_entries[expert_id] = slot_id
            self.runtime.h2d_bytes += self.file_bytes
            self.runtime.misses += 1
            if source == "nvme":
                self.runtime.nvme_bytes += self.file_bytes
        if source == "gpu":
            self.runtime.hits += 1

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
        qweight = packed_view(raw, self.layout, projection + ".qweight")
        qzeros = packed_view(raw, self.layout, projection + ".qzeros")
        scales = packed_view(raw, self.layout, projection + ".scales")
        weight = dequantize_gemm(qweight, qzeros, scales).to(x.dtype)
        output = F.linear(x, weight)
        del weight
        return output

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        self.invocation += 1
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=8).permute(2, 1, 0)
            selected = (mask.sum(dim=(-1, -2)) > 0).nonzero().flatten().tolist()
        if self.runtime.record_oracle:
            self.runtime.routing.append({
                "layer": self.layer, "invocation": self.invocation,
                "phase": self.runtime.phase,
                "top2": top_k_index.detach().cpu().tolist(),
                "expert_token_counts": torch.bincount(top_k_index.flatten(), minlength=8).cpu().tolist(),
            })
        for index, expert_id in enumerate(selected):
            raw = self.get(int(expert_id))
            if self.runtime.prefetch_depth and index + 1 < len(selected):
                next_id = int(selected[index + 1])
                if next_id not in self.gpu_entries:
                    self.get(next_id, prefetch=True)
            top_k_pos, token_idx = torch.where(mask[expert_id])
            x = hidden_states[token_idx]
            gate = self._linear(x, raw, "w1")
            up = self._linear(x, raw, "w3")
            activated = F.silu(gate) * up
            del gate, up
            down = self._linear(activated, raw, "w2")
            weighted = down * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, weighted.to(final.dtype))
        return final


class MixtralOffloadRuntime:
    """Main runtime: loads model with offloaded experts, runs inference."""

    def __init__(self, root: Path, *, gpu_capacity_per_layer: int = 2,
                 host_capacity_per_layer: int = 0, prefetch_depth: int = 0):
        self.root = Path(root)
        self.store = self.root / "artifacts/expert_store"
        self.source = self.root / "artifacts/source_weights"
        self.metadata = self.root / "artifacts/source_metadata"
        self.layout = json.loads((self.store / "expert_layout.json").read_text())

        # Page-aligned pinned staging buffer for O_DIRECT reads
        self.staging = torch.empty(self.layout["file_bytes"], dtype=torch.uint8, pin_memory=True)
        if self.staging.data_ptr() % 4096:
            raise RuntimeError("Pinned staging buffer is not page aligned for O_DIRECT")
        self.staging_view = memoryview(self.staging.numpy())

        self.gpu_capacity_per_layer = gpu_capacity_per_layer
        self.host_capacity_per_layer = host_capacity_per_layer
        self.prefetch_depth = prefetch_depth

        if not 1 <= gpu_capacity_per_layer <= 8 or not 0 <= host_capacity_per_layer <= 8:
            raise ValueError("Cache capacities must be within the eight experts per layer")
        if prefetch_depth not in (0, 1):
            raise ValueError("Only zero or one expert of router-guided staging is supported")
        if prefetch_depth and gpu_capacity_per_layer < 2:
            raise ValueError("Staging one future expert requires at least two GPU slots per layer")

        config_data = json.loads((self.metadata / "config.json").read_text())
        config_data.pop("quantization_config", None)
        self.config = MixtralConfig(**config_data)
        self.tokenizer = AutoTokenizer.from_pretrained(self.metadata)

        self.record_oracle = False
        self.phase = "prefill"
        self.events: list[dict] = []
        self.routing: list[dict] = []
        self.h2d_bytes = self.nvme_bytes = self.hits = self.misses = 0

        with torch.device("meta"):
            model = MixtralForCausalLM(self.config)
        for layer in model.model.layers:
            layer.mlp.experts = nn.Identity()
        model.bfloat16()
        model.to_empty(device="cuda")

        rotary = model.model.rotary_emb
        inv_freq, _ = rotary.compute_default_rope_parameters(self.config)
        inv_freq = inv_freq.to("cuda")
        rotary.inv_freq = nn.Buffer(inv_freq, persistent=False)
        rotary.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

        self._load_nonexperts(model)
        self.experts = []
        for layer_id, layer in enumerate(model.model.layers):
            expert = OffloadedExperts(self, layer_id)
            layer.mlp.experts = expert
            self.experts.append(expert)
        self.model = model.eval()

    def _load_nonexperts(self, model: MixtralForCausalLM) -> None:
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
                            continue
                        mapped = name.replace(".block_sparse_moe.", ".mlp.")
                        if name.endswith(".qweight"):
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
        for expert in self.experts:
            expert.reset(gpu=gpu, host=host)

    def run_ids(self, input_ids: torch.Tensor, *, output_tokens: int = 2,
                record_oracle: bool = False) -> dict:
        self.events = []
        self.routing = []
        self.record_oracle = record_oracle
        self.h2d_bytes = self.nvme_bytes = self.hits = self.misses = 0
        generated = []
        current = input_ids.to("cuda")
        cache = None
        prefill_end = None
        step_end = []
        torch.cuda.synchronize()
        start = perf_counter_ns()
        with torch.inference_mode():
            for step in range(output_tokens):
                self.phase = "prefill" if step == 0 else "decode"
                result = self.model(input_ids=current, past_key_values=cache,
                                    use_cache=True, logits_to_keep=1)
                if not torch.isfinite(result.logits).all():
                    raise FloatingPointError(f"Non-finite Mixtral logits at generation step {step}")
                token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
                generated.append(int(token.item()))
                torch.cuda.synchronize()
                step_end.append(perf_counter_ns())
                if step == 0:
                    prefill_end = step_end[0]
                current = token
                cache = result.past_key_values
        torch.cuda.synchronize()
        end = perf_counter_ns()
        self.record_oracle = False
        return {"generated_ids": generated, "duration_ms": (end - start) / 1e6,
                "start_ns": start, "prefill_end_ns": prefill_end, "end_ns": end,
                "step_end_ns": step_end,
                "gpu_hits": self.hits, "gpu_misses": self.misses,
                "h2d_bytes": self.h2d_bytes, "nvme_bytes": self.nvme_bytes,
                "events": self.events if record_oracle else None,
                "routing": self.routing if record_oracle else None}
