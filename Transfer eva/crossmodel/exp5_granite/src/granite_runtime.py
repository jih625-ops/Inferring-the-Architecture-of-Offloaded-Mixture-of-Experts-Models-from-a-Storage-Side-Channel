#!/usr/bin/env python3
"""③ GraniteMoe (granite-3.0-3b-a800m) 卸载运行时（bf16）。

GraniteMoe 的 MoE 块 = router + 批量 experts，**无 shared expert**，全部层均为 MoE。
每个 MoE 层 offload E 个 routed expert（从 .bin 冷加载流入 GPU）。事件 schema 与其它实验一致。
router（每层 always-on、极小）不 offload，直接从检查点加载。

注意（与前序实验相同的白盒边界）：构建模型需要 config（top_k 等）才能真正跑推理；
架构**推断**（infer_architecture.py）只吃加载事件时序 + 带宽常数，不读 config、不用标签。
"""
from __future__ import annotations
import json, os, re
from collections import OrderedDict
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import GraniteMoeForCausalLM, GraniteMoeConfig, AutoTokenizer


class OffloadedGraniteMoE(nn.Module):
    def __init__(self, runtime, layer, router_weight, top_k):
        super().__init__()
        self.runtime, self.layer = runtime, layer
        self.top_k = top_k
        self.register_buffer("router_weight", router_weight, persistent=False)  # [E, hidden]
        self.ldir = runtime.store / f"layer_{layer:02d}"
        self.lay = runtime.layout["layers"][str(layer)]
        self.n_exp = runtime.layout["num_experts"]
        self.slots = [torch.empty(runtime.max_expert_bytes, dtype=torch.uint8, device="cuda")
                      for _ in range(runtime.gpu_capacity_per_layer)]
        self.gpu_entries = OrderedDict()
        self.host_entries = OrderedDict()     # DRAM 二级缓存（三级拓扑；可分页）

    def reset(self, *, gpu=True, host=True):
        if gpu:
            self.gpu_entries.clear()
        if host:
            self.host_entries.clear()

    def _host_bytes(self, path, eid, fb):
        if eid in self.host_entries:
            raw = self.host_entries.pop(eid); self.host_entries[eid] = raw
            return raw, "host", None, None                 # 直接从 DRAM 副本 H2D（shared 判定用字节数，不依赖 H2D 时长）
        fd = os.open(str(path), os.O_RDONLY | os.O_DIRECT)
        rs = perf_counter_ns()
        try:
            n = os.preadv(fd, [self.runtime.staging_view[:fb]], 0); re_ = perf_counter_ns()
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
        return raw, "nvme", rs, re_

    def get(self, eid):
        if eid in self.gpu_entries:
            slot_id, fb, meta = self.gpu_entries.pop(eid); self.gpu_entries[eid] = (slot_id, fb, meta)
            return self.slots[slot_id], meta
        meta = self.lay["routed"]; fb = meta["file_bytes"]
        path = self.ldir / f"expert_{eid:02d}.bin"
        used = {s for s, _, _ in self.gpu_entries.values()}
        slot_id = (next(i for i in range(len(self.slots)) if i not in used)
                   if len(self.gpu_entries) < len(self.slots) else self.gpu_entries.popitem(last=False)[1][0])
        raw, source, rs, re_ = self._host_bytes(path, eid, fb)
        cs = perf_counter_ns()
        self.slots[slot_id][:fb].copy_(raw, non_blocking=True)
        torch.cuda.synchronize(); ce = perf_counter_ns()
        self.gpu_entries[eid] = (slot_id, fb, meta)
        if self.runtime.record_oracle:
            self.runtime.events.append({"layer": self.layer, "expert_id": eid, "source": source,
                "phase": self.runtime.phase, "nvme_read_start_ns": rs, "nvme_read_end_ns": re_,
                "h2d_start_ns": cs, "h2d_end_ns": ce, "ready_ns": perf_counter_ns(),
                "nvme_bytes": fb if source == "nvme" else 0, "h2d_bytes": fb})
        self.runtime.misses += 1
        return self.slots[slot_id], meta

    def _w(self, slot, meta, part):
        t = meta["tensors"][part]
        return slot[t["offset"]:t["offset"]+t["nbytes"]].view(torch.bfloat16).view(*t["shape"])

    def _mlp(self, x, slot, meta):
        gate, up = F.linear(x, self._w(slot, meta, "gate_up")).chunk(2, dim=-1)
        h = F.silu(gate) * up
        return F.linear(h, self._w(slot, meta, "down"))

    def forward(self, layer_input):
        B, S, H = layer_input.shape
        x = layer_input.reshape(-1, H)
        logits = F.linear(x, self.router_weight.to(x.dtype)).float()
        topv, topi = logits.topk(self.top_k, dim=-1)
        tw = torch.softmax(topv, dim=-1).type_as(x)
        final = torch.zeros_like(x)
        with torch.no_grad():
            mask = F.one_hot(topi, num_classes=self.n_exp).permute(2, 1, 0)
            selected = (mask.sum(dim=(-1, -2)) > 0).nonzero().flatten().tolist()
        if self.runtime.record_oracle:
            self.runtime.routing.append({"layer": self.layer, "phase": self.runtime.phase,
                                         "topk": topi.detach().cpu().tolist()})
        for eid in selected:
            slot, meta = self.get(int(eid))
            pos, tok = torch.where(mask[eid])
            out = self._mlp(x[tok], slot, meta)
            final.index_add_(0, tok, (out * tw[tok, pos, None]).to(final.dtype))
        return final.view(B, S, H)


class GraniteOffloadRuntime:
    def __init__(self, model_src, store, *, gpu_capacity_per_layer=1,
                 host_capacity_per_layer=0):
        self.source = Path(model_src); self.store = Path(store)
        self.layout = json.loads((self.store / "layout.json").read_text())
        _cfg = json.loads((self.source / "config.json").read_text())
        _cfg.pop("rope_scaling", None)
        self.config = GraniteMoeConfig.from_dict(_cfg)
        self.top_k = self.config.num_experts_per_tok            # 仅为让模型能跑；推断不用
        self.tokenizer = AutoTokenizer.from_pretrained(self.source)
        self.gpu_capacity_per_layer = gpu_capacity_per_layer
        self.host_capacity_per_layer = host_capacity_per_layer
        self.max_expert_bytes = max(v["routed"]["file_bytes"] for v in self.layout["layers"].values())
        self.staging = torch.empty(self.max_expert_bytes, dtype=torch.uint8, pin_memory=True)
        if self.staging.data_ptr() % 4096:
            raise RuntimeError("staging not aligned")
        self.staging_view = memoryview(self.staging.numpy())
        self.record_oracle = False; self.phase = "prefill"
        self.events, self.routing = [], []; self.misses = 0
        self._ck = None
        self._build()

    def _ckget(self, name):
        if self._ck is None:
            idx = json.loads((self.source / "model.safetensors.index.json").read_text())["weight_map"]
            self._ck = (idx, {})
        idx, cache = self._ck
        s = idx[name]
        if s not in cache:
            cache[s] = safe_open(self.source / s, framework="pt", device="cpu")
        return cache[s].get_tensor(name)

    def _build(self):
        with torch.device("meta"):
            model = GraniteMoeForCausalLM(self.config)
        moe_layers = [int(L) for L in self.layout["moe_layer_indices"]]
        for i in moe_layers:                                    # 置空 offload 部分，避免 materialize
            model.model.layers[i].block_sparse_moe = nn.Identity()
        model.bfloat16(); model.to_empty(device="cuda")
        # to_empty 让 rotary_emb 的 inv_freq 变成未初始化垃圾；重建一个正确的（构造时算好 inv_freq）
        from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeRotaryEmbedding
        model.model.rotary_emb = GraniteMoeRotaryEmbedding(self.config).to("cuda")
        self._load_nonexperts(model)
        for i in moe_layers:
            rw = self._ckget(f"model.layers.{i}.block_sparse_moe.router.layer.weight").to(torch.bfloat16).cuda()
            model.model.layers[i].block_sparse_moe = OffloadedGraniteMoE(self, i, rw, self.top_k)
        self.model = model.eval()
        self.experts = [model.model.layers[i].block_sparse_moe for i in moe_layers]
        self.moe_layers = moe_layers
        self._ck = None

    def _load_nonexperts(self, model):
        idx = json.loads((self.source / "model.safetensors.index.json").read_text())["weight_map"]
        names = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
        loaded = set()
        with torch.no_grad():
            for shard in sorted(set(idx.values())):
                with safe_open(self.source / shard, framework="pt", device="cpu") as ck:
                    for name in idx:
                        if idx[name] != shard or "block_sparse_moe" in name:
                            continue
                        if name not in names:
                            continue
                        model.get_parameter(name).copy_(ck.get_tensor(name).to("cuda"))
                        loaded.add(name)
                print(f"loaded nonexperts from {shard}", flush=True)
        want = {n for n in names if "block_sparse_moe" not in n and "rotary_emb" not in n}
        missing = want - loaded
        if missing:
            print(f"[warn] {len(missing)} non-MoE params not in checkpoint: {sorted(missing)[:6]}", flush=True)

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
