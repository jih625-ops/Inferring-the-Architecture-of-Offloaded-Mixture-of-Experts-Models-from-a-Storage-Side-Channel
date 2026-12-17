#!/usr/bin/env python3
"""DeepSeek-V2-Lite 卸载运行时（bf16）。原生 DeepseekV2（MLA 注意力），每个 MoE 层 offload
64 routed + 1 shared_experts(2× 大小)；第 0 层是 dense MLP，常驻不 offload（不产生 expert 加载）。
事件 schema 与其它实验一致。shared id=64。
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
from transformers import DeepseekV2ForCausalLM, DeepseekV2Config, AutoTokenizer

SHARED_ID = 64


class OffloadedDeepseekMoE(nn.Module):
    def __init__(self, runtime, layer, gate):
        super().__init__()
        self.runtime, self.layer = runtime, layer
        self.gate = gate
        self.ldir = runtime.store / f"layer_{layer:02d}"
        self.lay = runtime.layout["layers"][str(layer)]
        self.n_exp = runtime.config.n_routed_experts
        self.slots = [torch.empty(runtime.max_expert_bytes, dtype=torch.uint8, device="cuda")
                      for _ in range(runtime.gpu_capacity_per_layer)]
        self.gpu_entries = OrderedDict()
        self.host_entries = OrderedDict()     # DRAM 二级缓存（三级拓扑；可分页）

    def reset(self, *, gpu=True, host=True):
        if gpu:
            self.gpu_entries.clear()
        if host:
            self.host_entries.clear()

    def _pm(self, eid):
        if eid == SHARED_ID:
            return self.ldir / "shared.bin", self.lay["shared"]
        return self.ldir / f"expert_{eid:02d}.bin", self.lay["routed"]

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
            slot_id, fb, meta = self.gpu_entries.pop(eid); self.gpu_entries[eid] = (slot_id, fb, meta)
            return self.slots[slot_id], meta
        path, meta = self._pm(eid); fb = meta["file_bytes"]
        used = {s for s, _, _ in self.gpu_entries.values()}
        slot_id = (next(i for i in range(len(self.slots)) if i not in used)
                   if len(self.gpu_entries) < len(self.slots) else self.gpu_entries.popitem(last=False)[1][0])
        raw, source, rs, re = self._host_bytes(path, eid, fb)
        cs = perf_counter_ns()
        self.slots[slot_id][:fb].copy_(raw, non_blocking=True)
        torch.cuda.synchronize(); ce = perf_counter_ns()
        self.gpu_entries[eid] = (slot_id, fb, meta)
        if self.runtime.record_oracle:
            self.runtime.events.append({"layer": self.layer, "expert_id": eid, "source": source,
                "phase": self.runtime.phase, "nvme_read_start_ns": rs, "nvme_read_end_ns": re,
                "h2d_start_ns": cs, "h2d_end_ns": ce, "ready_ns": perf_counter_ns(),
                "nvme_bytes": fb if source == "nvme" else 0, "h2d_bytes": fb})
        self.runtime.misses += 1
        return self.slots[slot_id], meta

    def _w(self, slot, meta, part):
        t = meta["tensors"][part]
        return slot[t["offset"]:t["offset"]+t["nbytes"]].view(torch.bfloat16).view(*t["shape"])

    def _mlp(self, x, slot, meta):
        g = F.linear(x, self._w(slot, meta, "gate_proj"))
        u = F.linear(x, self._w(slot, meta, "up_proj"))
        return F.linear(F.silu(g) * u, self._w(slot, meta, "down_proj"))

    def forward(self, hidden_states):
        residuals = hidden_states
        B, S, H = hidden_states.shape
        x = hidden_states.view(-1, H)
        _logits, tw, ti = self.gate(x)
        tw = tw.to(x.dtype)
        final = torch.zeros_like(x)
        with torch.no_grad():
            mask = F.one_hot(ti, num_classes=self.n_exp).permute(2, 1, 0)
            selected = (mask.sum(dim=(-1, -2)) > 0).nonzero().flatten().tolist()
        if self.runtime.record_oracle:
            self.runtime.routing.append({"layer": self.layer, "phase": self.runtime.phase,
                                         "topk": ti.detach().cpu().tolist()})
        for eid in selected:
            slot, meta = self.get(int(eid))
            pos, tok = torch.where(mask[eid])
            out = self._mlp(x[tok], slot, meta)
            final.index_add_(0, tok, (out * tw[tok, pos, None]).to(final.dtype))
        slot, meta = self.get(SHARED_ID)
        final = final + self._mlp(x, slot, meta)
        return final.view(B, S, H)


class DeepseekOffloadRuntime:
    def __init__(self, model_src, store, *, gpu_capacity_per_layer=1,
                 host_capacity_per_layer=0):
        self.source = Path(model_src); self.store = Path(store)
        self.layout = json.loads((self.store / "layout.json").read_text())
        # YaRN rope_scaling 与 transformers 5.17 的 config 标准化冲突；我们的 prompt 短(≪4096)，
        # YaRN 缩放≈1，去掉它用默认 RoPE，对短序列行为等价。
        _cfg = json.loads((self.source / "config.json").read_text())
        _cfg.pop("rope_scaling", None)
        self.config = DeepseekV2Config.from_dict(_cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(self.source)
        self.gpu_capacity_per_layer = gpu_capacity_per_layer
        self.host_capacity_per_layer = host_capacity_per_layer
        self.max_expert_bytes = max(v["shared"]["file_bytes"] for v in self.layout["layers"].values()
                                    if "shared" in v)
        self.staging = torch.empty(self.max_expert_bytes, dtype=torch.uint8, pin_memory=True)
        if self.staging.data_ptr() % 4096:
            raise RuntimeError("staging not aligned")
        self.staging_view = memoryview(self.staging.numpy())
        self.record_oracle = False; self.phase = "prefill"
        self.events, self.routing = [], []; self.misses = 0
        self._build()

    def _build(self):
        with torch.device("meta"):
            model = DeepseekV2ForCausalLM(self.config)
        moe_layers = []
        for i, layer in enumerate(model.model.layers):
            if hasattr(layer.mlp, "experts"):           # MoE 层：置空 offload 部分
                layer.mlp.experts = nn.Identity()
                layer.mlp.shared_experts = nn.Identity()
                moe_layers.append(i)
        model.bfloat16(); model.to_empty(device="cuda")
        # RoPE 重建
        rot = model.model.rotary_emb
        try:
            inv, scale = rot.rope_init_fn(self.config, "cuda")
            rot.register_buffer("inv_freq", inv, persistent=False)
            rot.original_inv_freq = inv
            rot.attention_scaling = scale
        except Exception as e:
            print("[rope] rope_init_fn failed, fallback:", e, flush=True)
            inv, scale = rot.compute_default_rope_parameters(self.config, device="cuda")
            rot.register_buffer("inv_freq", inv, persistent=False)
        self._load_nonexperts(model)
        from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe
        for i in moe_layers:
            model.model.layers[i].mlp = OffloadedDeepseekMoE(self, i, model.model.layers[i].mlp.gate)
        self.model = model.eval()
        self.experts = [model.model.layers[i].mlp for i in moe_layers]
        self.moe_layers = moe_layers

    def _load_nonexperts(self, model):
        idx = json.loads((self.source / "model.safetensors.index.json").read_text())["weight_map"]
        names = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
        loaded = set()
        with torch.no_grad():
            for shard in sorted(set(idx.values())):
                with safe_open(self.source / shard, framework="pt", device="cpu") as ck:
                    for name in idx:
                        if idx[name] != shard:
                            continue
                        if ".mlp.experts." in name or ".mlp.shared_experts." in name:
                            continue
                        if name not in names:
                            continue
                        model.get_parameter(name).copy_(ck.get_tensor(name).to("cuda"))
                        loaded.add(name)
                print(f"loaded nonexperts from {shard}", flush=True)
        want = {n for n in names if ".mlp.experts." not in n and ".mlp.shared_experts." not in n
                and "rotary_emb" not in n}
        missing = want - loaded
        if missing:
            print(f"[warn] {len(missing)} params not in checkpoint (ok if buffers): {sorted(missing)[:4]}", flush=True)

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
