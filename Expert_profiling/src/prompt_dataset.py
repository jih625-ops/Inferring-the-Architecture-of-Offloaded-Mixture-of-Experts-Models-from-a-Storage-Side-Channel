#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""基准混合提示词数据集（科研常用多类）：MMLU(知识) + HumanEval(代码) + GSM8K(数学) + Alpaca(开放对话)。

目的：把单次采集的提示词从原来的 3 条手写句子换成**多领域、够多样**的真实数据集样本，
最大化 MoE 路由覆盖，让每层专家数 E 的覆盖下界尽量顶到真值（小池精确、大不均衡池抬高）。

- 确定性：固定 seed 采样，物化到 artifacts/prompts_benchmark_mix.json；所有实验脚本共用同一组、离线可复现。
- 用法：`from prompt_dataset import PROMPTS`（list[str]）。首次导入会联网下载并写缓存，之后读缓存。
- 可调：环境变量 PROMPT_N_PER_CAT（每类条数，默认 8 → 共 32）、PROMPT_MAX_CHARS（单条截断，默认 1400）、
  PROMPT_SEED（默认 0）、PROMPT_REBUILD=1 强制重建缓存。
"""
from __future__ import annotations
import json, os, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # Expert_profiling/
CACHE = ROOT / "artifacts" / "prompts_benchmark_mix.json"

N_PER_CAT = int(os.environ.get("PROMPT_N_PER_CAT", "8"))
MAX_CHARS = int(os.environ.get("PROMPT_MAX_CHARS", "1400"))
SEED = int(os.environ.get("PROMPT_SEED", "0"))
REBUILD = os.environ.get("PROMPT_REBUILD", "") == "1"

# 四个领域源（HF datasets 公开集）
SOURCES = [
    ("knowledge", "cais/mmlu", "all", "test"),
    ("code", "openai/openai_humaneval", None, "test"),
    ("math", "openai/gsm8k", "main", "test"),
    ("chat", "tatsu-lab/alpaca", None, "train"),
]


def _fmt(cat, ex):
    if cat == "knowledge":
        ch = ex.get("choices") or []
        letters = [f"{chr(65+i)}. {c}" for i, c in enumerate(ch)]
        return (ex["question"].strip() + "\n" + "\n".join(letters)).strip()
    if cat == "code":
        return ex["prompt"].rstrip()                 # 函数签名 + docstring，天然续写提示
    if cat == "math":
        return ex["question"].strip()
    if cat == "chat":
        inp = (ex.get("input") or "").strip()
        base = ex["instruction"].strip()
        return (base + ("\n" + inp if inp else "")).strip()
    return str(ex)


def _build():
    from datasets import load_dataset
    rng = random.Random(SEED)
    items = []
    for cat, repo, cfg, split in SOURCES:
        ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
        idx = rng.sample(range(len(ds)), min(N_PER_CAT, len(ds)))
        for i in idx:
            t = _fmt(cat, ds[i])
            if not t:
                continue
            if len(t) > MAX_CHARS:
                t = t[:MAX_CHARS].rstrip()
            items.append({"text": t, "category": cat, "source": repo, "row": int(i)})
        print(f"[prompt_dataset] {cat:>9} <- {repo}: {sum(1 for x in items if x['category']==cat)} prompts", flush=True)
    meta = {"seed": SEED, "n_per_cat": N_PER_CAT, "max_chars": MAX_CHARS,
            "total": len(items), "sources": [s[1] for s in SOURCES]}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"meta": meta, "prompts": items}, ensure_ascii=False, indent=1))
    print(f"[prompt_dataset] wrote {CACHE} ({len(items)} prompts)", flush=True)
    return items


def _load_or_build():
    if CACHE.exists() and not REBUILD:
        d = json.loads(CACHE.read_text())
        m = d.get("meta", {})
        if m.get("seed") == SEED and m.get("n_per_cat") == N_PER_CAT and m.get("max_chars") == MAX_CHARS:
            return d["prompts"]
    return _build()


_ITEMS = _load_or_build()
PROMPTS = [x["text"] for x in _ITEMS]
CATEGORIES = [x["category"] for x in _ITEMS]


if __name__ == "__main__":
    from collections import Counter
    print("total:", len(PROMPTS), "| by cat:", dict(Counter(CATEGORIES)))
    for p, c in list(zip(PROMPTS, CATEGORIES))[:3]:
        print(f"\n--- [{c}] ({len(p)} chars) ---\n{p[:200]}")
