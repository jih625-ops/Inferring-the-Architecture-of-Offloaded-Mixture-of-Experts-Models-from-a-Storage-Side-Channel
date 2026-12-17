#!/usr/bin/env python3
"""OLMoE-1B-7B 卸载运行时（bf16，无量化，无 shared expert）。镜像 qwen_runtime，事件 schema 一致。
每层：router gate 常驻 GPU；64 个 routed expert 卸载到 NVMe。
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
from transformers import OlmoeForCausalLM, OlmoeConfig, AutoTokenizer


class OffloadedOlmoeMoE(nn.Module):
    def __init__(self, runtime, layer, gate: nn.Module):
        super().__init__()
        self.runtime, self.layer = runtime, layer
        self.gate = gate
        self.ldir = runtime.store / f"layer_{layer:02d}"
        self.meta = runtime.layout["layers"][str(layer)]["routed"]
        self.n_exp = runtime.config.num_experts
        self.slots = [torch.empty(runtime.max_expert_bytes, dtype=torch.uint8, device="cuda")
                      for _ in range(runtime.gpu_capacity_per_layer)]
        self.gpu_entries = OrderedDict()
        self.host_entries = OrderedDict()     # DRAM 二级缓存（三级拓扑；可分页）
        self.invocation = 0

    def reset(self, *, gpu=True, host=True):
        if gpu:
            self.gpu_entries.clear()
        if host:
            self.host_entries.clear()
        self.invocation = 0

    def _host_bytes(self, path, eid, fb):
        if eid in self.host_entries:
            raw = self.host_entries.pop(eid); self.host_entries[eid] = raw
            return raw, "host", None, None                 # 直接从 DRAM 副本 H2D（shared 判定用字节数，不依赖 H2D 时长）
        fd = os.open(str(path), os.O_RDONLY | os.O_DIRECT)
        rs = perf_counter_ns()
        try:
            n = os.preadv(fd, [self.runtime.staging_view[:fb]], 0); re = perf_counter_ns()
            if n != fb:
                raise OSError(f"short read {n}/{fb}")
        finally:
            os.close(fd)
        raw = self.runtime.staging[:fb]
        if self.runtime.host_capacity_per_layer:
            cached = torch.empty(fb, dtype=torch.uint8); cached.copy_(self.runtime.staging[:fb])
            self.host_entries[eid] = cached
            while len(self.host_entries) > self.runtime.host_capacity_per_layer:
                self.host_entries.popitem(last=False)
            raw = cached
        return raw, "nvme", rs, re

    def get(self, eid):
        if eid in self.gpu_entries:
            slot_id = self.gpu_entries.pop(eid); self.gpu_entries[eid] = slot_id
            return self.slots[slot_id]
        fb = self.meta["file_bytes"]
        used = set(self.gpu_entries.values())
        if len(self.gpu_entries) < len(self.slots):
            slot_id = next(i for i in range(len(self.slots)) if i not in used)
        else:
            _, slot_id = self.gpu_entries.popitem(last=False)
        raw, source, rs, re = self._host_bytes(self.ldir / f"expert_{eid:02d}.bin", eid, fb)
        cs = perf_counter_ns()
        self.slots[slot_id][:fb].copy_(raw, non_blocking=True)
        torch.cuda.synchronize(); ce = perf_counter_ns()
        self.gpu_entries[eid] = slot_id
        if self.runtime.record_oracle:
            self.runtime.events.append({
                "layer": self.layer, "expert_id": eid, "source": source,
                "phase": self.runtime.phase,
                "nvme_read_start_ns": rs, "nvme_read_end_ns": re,
                "h2d_start_ns": cs, "h2d_end_ns": ce, "ready_ns": perf_counter_ns(),
                "nvme_bytes": fb if source == "nvme" else 0, "h2d_bytes": fb})
        self.runtime.misses += 1
        return self.slots[slot_id]

    def _w(self, slot, part):
        t = self.meta["tensors"][part]
        return slot[t["offset"]:t["offset"] + t["nbytes"]].view(torch.bfloat16).view(*t["shape"])

    def _mlp(self, x, slot):
        g = F.linear(x, self._w(slot, "gate_proj"))
        u = F.linear(x, self._w(slot, "up_proj"))
        return F.linear(F.silu(g) * u, self._w(slot, "down_proj"))

    def forward(self, hidden_states):
        self.invocation += 1
        B, S, H = hidden_states.shape
        x = hidden_states.view(-1, H)
        _logits, rw, sel = self.gate(x)
        rw = rw.to(x.dtype)
        final = torch.zeros_like(x)
        with torch.no_grad():
            mask = F.one_hot(sel, num_classes=self.n_exp).permute(2, 1, 0)
            selected = (mask.sum(dim=(-1, -2)) > 0).nonzero().flatten().tolist()
        if self.runtime.record_oracle:
            self.runtime.routing.append({"layer": self.layer, "phase": self.runtime.phase,
                                         "topk": sel.detach().cpu().tolist()})
        for eid in selected:
            slot = self.get(int(eid))
            pos, tok = torch.where(mask[eid])
            out = self._mlp(x[tok], slot)
            final.index_add_(0, tok, (out * rw[tok, pos, None]).to(final.dtype))
        return final.view(B, S, H)


class OlmoeOffloadRuntime:
    def __init__(self, model_src: Path, store: Path, *, gpu_capacity_per_layer=1,
                 host_capacity_per_layer=0):
        self.source = Path(model_src); self.store = Path(store)
        self.layout = json.loads((self.store / "layout.json").read_text())
        self.config = OlmoeConfig(**json.loads((self.source / "config.json").read_text()))
        self.tokenizer = AutoTokenizer.from_pretrained(self.source)
        self.gpu_capacity_per_layer = gpu_capacity_per_layer
        self.host_capacity_per_layer = host_capacity_per_layer
        self.max_expert_bytes = max(self.layout["layers"][str(L)]["routed"]["file_bytes"]
                                    for L in range(self.config.num_hidden_layers))
        self.staging = torch.empty(self.max_expert_bytes, dtype=torch.uint8, pin_memory=True)
        if self.staging.data_ptr() % 4096:
            raise RuntimeError("staging not page-aligned")
        self.staging_view = memoryview(self.staging.numpy())
        self.record_oracle = False; self.phase = "prefill"
        self.events, self.routing = [], []; self.misses = 0
        self._build()

    def _build(self):
        with torch.device("meta"):
            model = OlmoeForCausalLM(self.config)
        for layer in model.model.layers:
            layer.mlp.experts = nn.Identity()
        model.bfloat16(); model.to_empty(device="cuda")
        rot = model.model.rotary_emb
        inv, _ = rot.compute_default_rope_parameters(self.config, device="cuda")
        rot.inv_freq = nn.Buffer(inv, persistent=False)
        rot.original_inv_freq = nn.Buffer(inv.clone(), persistent=False)
        self._load_nonexperts(model)
        for i, layer in enumerate(model.model.layers):
            layer.mlp = OffloadedOlmoeMoE(self, i, layer.mlp.gate)
        self.model = model.eval()
        self.experts = [l.mlp for l in model.model.layers]

    def _load_nonexperts(self, model):
        idx = json.loads((self.source / "model.safetensors.index.json").read_text())["weight_map"]
        loaded = set()
        with torch.no_grad():
            for shard in sorted(set(idx.values())):
                with safe_open(self.source / shard, framework="pt", device="cpu") as ck:
                    for name, loc in idx.items():
                        if loc != shard or ".mlp.experts." in name:
                            continue
                        model.get_parameter(name).copy_(ck.get_tensor(name).to("cuda"))
                        loaded.add(name)
                print(f"loaded nonexperts from {shard}", flush=True)
        expected = {n for n, _ in model.named_parameters() if ".mlp.experts." not in n}
        if expected - loaded:
            raise RuntimeError(f"missing: {sorted(expected-loaded)[:5]}")

    def reset(self, **kw):
        for e in self.experts:
            e.reset(**kw)

    def run_ids(self, input_ids, *, output_tokens=6, record_oracle=False):
        self.events, self.routing = [], []; self.record_oracle = record_oracle; self.misses = 0
        gen, cur, cache = [], input_ids.to("cuda"), None
        torch.cuda.synchronize(); start = perf_counter_ns(); step_end = []; prefill_end = None
        with torch.inference_mode():
            for step in range(output_tokens):
                self.phase = "prefill" if step == 0 else "decode"
                out = self.model(input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1)
                tok = out.logits[:, -1].argmax(-1, keepdim=True)
                gen.append(int(tok.item()))
                torch.cuda.synchronize(); step_end.append(perf_counter_ns())
                if step == 0:
                    prefill_end = step_end[0]
                cur, cache = tok, out.past_key_values
        torch.cuda.synchronize(); end = perf_counter_ns(); self.record_oracle = False
        return {"generated_ids": gen, "start_ns": start, "prefill_end_ns": prefill_end,
                "step_end_ns": step_end, "end_ns": end, "gpu_misses": self.misses,
                "events": self.events if record_oracle else None}
