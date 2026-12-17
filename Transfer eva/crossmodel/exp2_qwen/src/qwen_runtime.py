#!/usr/bin/env python3
"""Qwen1.5-MoE-A2.7B 卸载运行时（bf16，无量化）。镜像 mixtral_runtime 的三级卸载与事件 schema，
使 Phase A 的架构推断逻辑可直接复用。

每层：router gate + shared_expert_gate 常驻 GPU；60 个 routed expert + 1 个 shared expert 的权重
放在 NVMe（expert_store_qwen），按需 O_DIRECT 读入 pinned staging 再 H2D 搬到 GPU 槽，recordevents。
shared expert 用特殊 id=60 标记（更大，每 token 必加载）。
"""
from __future__ import annotations
import json, os
from collections import OrderedDict
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Qwen2MoeForCausalLM, Qwen2MoeConfig, AutoTokenizer

SHARED_ID = 60  # routed 为 0..59，shared 记为 60


class OffloadedQwenMoE(nn.Module):
    """替换 Qwen2MoeSparseMoeBlock：router 常驻，expert 从 NVMe 卸载。"""
    def __init__(self, runtime, layer, gate: nn.Linear, shared_gate: nn.Linear):
        super().__init__()
        self.runtime, self.layer = runtime, layer
        self.gate = gate                       # hidden -> 60
        self.shared_expert_gate = shared_gate  # hidden -> 1
        self.ldir = runtime.store / f"layer_{layer:02d}"
        self.lay = runtime.layout["layers"][str(layer)]
        self.top_k = runtime.config.num_experts_per_tok
        self.n_exp = runtime.config.num_experts
        # GPU 槽：uint8，容纳最大 expert（shared）。主实验 capacity=1 → 每次都是未命中（信号强）。
        self.slots = [torch.empty(runtime.max_expert_bytes, dtype=torch.uint8, device="cuda")
                      for _ in range(runtime.gpu_capacity_per_layer)]
        self.gpu_entries = OrderedDict()       # expert_id -> (slot_id, file_bytes, meta)
        self.host_entries = OrderedDict()      # expert_id -> pinned uint8 tensor（DRAM 二级缓存，三级拓扑用）
        self.invocation = 0

    def reset(self, *, gpu=True, host=True):
        if gpu:
            self.gpu_entries.clear()
        if host:
            self.host_entries.clear()
        self.invocation = 0

    def _host_bytes(self, path, eid, fb):
        """取 expert 原始字节：host 命中(不下盘) 或 NVMe 读。镜像 mixtral_runtime._host_data。
        host_capacity_per_layer=0 → 无 DRAM 层(两级 SSD→GPU)；>0 → 三级 SSD→DRAM→GPU。"""
        if eid in self.host_entries:                       # DRAM 命中：移到末尾(LRU)，无需下盘
            raw = self.host_entries.pop(eid); self.host_entries[eid] = raw
            return raw, "host", None, None                 # 直接从 DRAM 副本 H2D（shared 判定用字节数，不依赖 H2D 时长）
        staging = self.runtime.staging
        fd = os.open(str(path), os.O_RDONLY | os.O_DIRECT)
        rs = perf_counter_ns()
        try:
            n = os.preadv(fd, [self.runtime.staging_view[:fb]], 0)
            re = perf_counter_ns()
            if n != fb:
                raise OSError(f"short read {n}/{fb} for {path}")
        finally:
            os.close(fd)
        raw = staging[:fb]
        if self.runtime.host_capacity_per_layer:           # 开 DRAM 层：留一份副本，满了 LRU 淘汰
            # 可分页(非 pinned)：DRAM 缓存就是普通主机内存；pinned 不可交换，大 host_cap 会 OOM。
            cached = torch.empty(fb, dtype=torch.uint8)
            cached.copy_(staging[:fb]); self.host_entries[eid] = cached
            while len(self.host_entries) > self.runtime.host_capacity_per_layer:
                self.host_entries.popitem(last=False)
            raw = cached
        return raw, "nvme", rs, re

    def _path_meta(self, eid):
        if eid == SHARED_ID:
            return self.ldir / "shared.bin", self.lay["shared"]
        return self.ldir / f"expert_{eid:02d}.bin", self.lay["routed"]

    def get(self, eid):
        """把 expert eid 搬到 GPU 槽，返回 (slot_uint8, meta, file_bytes)，并记事件。"""
        if eid in self.gpu_entries:
            slot_id, fb, meta = self.gpu_entries.pop(eid)
            self.gpu_entries[eid] = (slot_id, fb, meta)
            return self.slots[slot_id], meta, fb
        path, meta = self._path_meta(eid)
        fb = meta["file_bytes"]
        # 选槽（capacity 内取空槽，否则 LRU 淘汰）
        used = {s for s, _, _ in self.gpu_entries.values()}
        if len(self.gpu_entries) < len(self.slots):
            slot_id = next(i for i in range(len(self.slots)) if i not in used)
        else:
            _, (slot_id, _, _) = self.gpu_entries.popitem(last=False)
        # 从主机侧取字节：DRAM 命中(source=host，无下盘) 或 NVMe 读
        raw, source, rs, re = self._host_bytes(path, eid, fb)
        # H2D 到槽
        cs = perf_counter_ns()
        self.slots[slot_id][:fb].copy_(raw, non_blocking=True)
        torch.cuda.synchronize()
        ce = perf_counter_ns()
        self.gpu_entries[eid] = (slot_id, fb, meta)
        if self.runtime.record_oracle:
            self.runtime.events.append({
                "layer": self.layer, "expert_id": eid, "source": source,
                "phase": self.runtime.phase,
                "nvme_read_start_ns": rs, "nvme_read_end_ns": re,
                "h2d_start_ns": cs, "h2d_end_ns": ce, "ready_ns": perf_counter_ns(),
                "nvme_bytes": fb if source == "nvme" else 0, "h2d_bytes": fb,
            })
        self.runtime.misses += 1
        return self.slots[slot_id], meta, fb

    def _w(self, slot, meta, part):
        t = meta["tensors"][part]
        buf = slot[t["offset"]:t["offset"] + t["nbytes"]]
        return buf.view(torch.bfloat16).view(*t["shape"])

    def _mlp(self, x, slot, meta):
        gate = F.linear(x, self._w(slot, meta, "gate_proj"))
        up = F.linear(x, self._w(slot, meta, "up_proj"))
        return F.linear(F.silu(gate) * up, self._w(slot, meta, "down_proj"))

    def forward(self, hidden_states):
        self.invocation += 1
        B, S, H = hidden_states.shape
        x = hidden_states.view(-1, H)
        # Qwen2MoeTopKRouter 返回 (logits, top_k 权重, top_k 索引)，已做完 softmax+topk
        _router_logits, rw, sel = self.gate(x)
        rw = rw.to(x.dtype)
        final = torch.zeros_like(x)
        with torch.no_grad():
            mask = F.one_hot(sel, num_classes=self.n_exp).permute(2, 1, 0)
            selected = (mask.sum(dim=(-1, -2)) > 0).nonzero().flatten().tolist()
        if self.runtime.record_oracle:
            self.runtime.routing.append({
                "layer": self.layer, "invocation": self.invocation,
                "phase": self.runtime.phase, "topk": sel.detach().cpu().tolist()})
        for eid in selected:
            slot, meta, _ = self.get(int(eid))
            pos, tok = torch.where(mask[eid])
            out = self._mlp(x[tok], slot, meta)
            final.index_add_(0, tok, (out * rw[tok, pos, None]).to(final.dtype))
        # shared expert（每 token 必算；sigmoid 门控）
        slot, meta, _ = self.get(SHARED_ID)
        shared = self._mlp(x, slot, meta)
        final = final + torch.sigmoid(self.shared_expert_gate(x)) * shared
        return final.view(B, S, H)


class QwenOffloadRuntime:
    def __init__(self, model_src: Path, store: Path, *, gpu_capacity_per_layer=1,
                 host_capacity_per_layer=0):
        self.source = Path(model_src)
        self.store = Path(store)
        self.layout = json.loads((self.store / "layout.json").read_text())
        self.config = Qwen2MoeConfig(**json.loads((self.source / "config.json").read_text()))
        self.tokenizer = AutoTokenizer.from_pretrained(self.source)
        self.gpu_capacity_per_layer = gpu_capacity_per_layer
        self.host_capacity_per_layer = host_capacity_per_layer   # 0=两级 SSD→GPU；>0=三级 SSD→DRAM→GPU
        # staging：pinned uint8，容纳最大 expert
        self.max_expert_bytes = max(self.layout["layers"][str(L)]["shared"]["file_bytes"]
                                    for L in range(self.config.num_hidden_layers))
        self.staging = torch.empty(self.max_expert_bytes, dtype=torch.uint8, pin_memory=True)
        if self.staging.data_ptr() % 4096:
            raise RuntimeError("staging not page-aligned")
        self.staging_view = memoryview(self.staging.numpy())
        self.record_oracle = False
        self.phase = "prefill"
        self.events, self.routing = [], []
        self.misses = 0
        self._build()

    def _build(self):
        with torch.device("meta"):
            model = Qwen2MoeForCausalLM(self.config)
        # 卸载的 expert 子模块在 to_empty 前置空，避免分配 28GB
        for layer in model.model.layers:
            layer.mlp.experts = nn.Identity()
            layer.mlp.shared_expert = nn.Identity()
        model.bfloat16()
        model.to_empty(device="cuda")
        # 重建 RoPE 非持久缓冲
        rot = model.model.rotary_emb
        inv, _ = rot.compute_default_rope_parameters(self.config, device="cuda")
        rot.inv_freq = nn.Buffer(inv, persistent=False)
        rot.original_inv_freq = nn.Buffer(inv.clone(), persistent=False)
        self._load_nonexperts(model)
        # 用已加载的 gate / shared_expert_gate 构造卸载 MoE
        for i, layer in enumerate(model.model.layers):
            g, sg = layer.mlp.gate, layer.mlp.shared_expert_gate
            layer.mlp = OffloadedQwenMoE(self, i, g, sg)
        self.model = model.eval()
        self.experts = [l.mlp for l in model.model.layers]

    def _load_nonexperts(self, model):
        idx = json.loads((self.source / "model.safetensors.index.json").read_text())["weight_map"]
        shards = sorted(set(idx.values()))
        loaded = set()
        with torch.no_grad():
            for shard in shards:
                with safe_open(self.source / shard, framework="pt", device="cpu") as ck:
                    for name, loc in idx.items():
                        if loc != shard:
                            continue
                        if ".mlp.experts." in name or ".mlp.shared_expert." in name:
                            continue  # 这些走卸载
                        model.get_parameter(name).copy_(ck.get_tensor(name).to("cuda"))
                        loaded.add(name)
                print(f"loaded nonexperts from {shard}", flush=True)
        expected = {n for n, _ in model.named_parameters()
                    if ".mlp.experts." not in n and ".mlp.shared_expert." not in n}
        missing = expected - loaded
        if missing:
            raise RuntimeError(f"missing non-expert params: {sorted(missing)[:5]} ...")

    def reset(self, **kw):
        for e in self.experts:
            e.reset(**kw)

    def run_ids(self, input_ids, *, output_tokens=6, record_oracle=False):
        self.events, self.routing = [], []
        self.record_oracle = record_oracle
        self.misses = 0
        gen, cur, cache = [], input_ids.to("cuda"), None
        torch.cuda.synchronize(); start = perf_counter_ns()
        step_end, prefill_end = [], None
        with torch.inference_mode():
            for step in range(output_tokens):
                self.phase = "prefill" if step == 0 else "decode"
                out = self.model(input_ids=cur, past_key_values=cache,
                                 use_cache=True, logits_to_keep=1)
                tok = out.logits[:, -1].argmax(-1, keepdim=True)
                gen.append(int(tok.item()))
                torch.cuda.synchronize(); step_end.append(perf_counter_ns())
                if step == 0:
                    prefill_end = step_end[0]
                cur, cache = tok, out.past_key_values
        torch.cuda.synchronize(); end = perf_counter_ns()
        self.record_oracle = False
        return {"generated_ids": gen, "start_ns": start, "prefill_end_ns": prefill_end,
                "step_end_ns": step_end, "end_ns": end, "gpu_misses": self.misses,
                "events": self.events if record_oracle else None}
