# MoE Offloading Side-Channel — Architecture Recovery

> **Status: work in progress — an actively developed research project.** The architecture-recovery
> results below are complete and reproducible. The probe refinement, a scheduling/perturbation **defense**,
> and cross-hardware validation are ongoing (see [Status and roadmap](#status-and-roadmap)); interfaces,
> numbers, and document structure may still change.

This repository has three parts: **`Expert_profiling/`** (Step 1 — white-box characterization),
**`Transfer eva/`** (Step 2 — cross-model recovery and the attacker-only end-to-end attack), and
**`Report/`** (project-level write-ups). Each step also carries its own report and figures.

Mixture-of-Experts models too large for VRAM are commonly run by keeping expert weights on NVMe and streaming the few that routing selects into the GPU on demand (`NVMe → pinned host DRAM → GPU`). Every expert load is a disk read followed by a host-to-GPU copy, and a co-located non-privileged process can time those events. This project shows that the timing alone leaks the model's MoE architecture skeleton — layer count, experts per layer, top-k, expert size, shared-expert presence and count, and offload topology — without reading any weights, routing, or output.

The work runs in two steps, one per top-level folder. The method is **derive the rules once, freeze them, then only apply**: Phase 1 characterizes the channel white-box on Mixtral (with oracle labels) and freezes the load-timing rules into `arch_rules.py` — thresholds set on Mixtral only, no per-model tuning; Phase 2 applies them blind, with no labels, to five held-out MoEs both from runtime load events (crossmodel) and from the attacker's own probes (probe_e2e).

![Methodology: Phase 1 derives and freezes the rules white-box on Mixtral; Phase 2 applies them blind to held-out models and to attacker probes.](Report/figures/methodology.png)

## System structure and the two channels

The victim streams each routed expert up the offload hierarchy — **NVMe SSD** (master copy) → **pinned host DRAM** (host cache, `host_cap` experts/layer) → **GPU** (resident, `gpu_cap = 1`/layer). A co-resident, unprivileged attacker shares the two buses and times its own micro-benchmarks on each: **Channel A** is the SSD→DRAM read (NVMe `O_DIRECT` probe), **Channel B** is the DRAM→GPU H2D copy (PCIe copy probe). Every victim expert load spikes the probe that shares that segment. Two-tier sets `host_cap = 0` (every load traverses both channels); three-tier caches experts in DRAM, so a hit skips the SSD read — the **Channel B (H2D) count stays cache-immune** while the Channel A (NVMe) count drops.

![System structure: victim streams experts SSD→DRAM→GPU; attacker shares the SSD (Channel A, NVMe) and the PCIe bus (Channel B, H2D).](Report/figures/system_architecture.png)

**Two deployment regimes.** In **two-tier** (`host_cap = 0`) DRAM is a pass-through staging buffer, so every load is an SSD read (A) then an H2D copy (B) — both channels fire and their counts agree. In **three-tier** (`host_cap = H`) DRAM caches `H` experts/layer: a hit serves the expert DRAM→GPU (Channel B only) and skips the SSD read, a miss traverses both. The **H2D (Channel B) count stays cache-immune** while the NVMe (Channel A) count drops as the cap grows.

![Two deployment regimes: two-tier fires both channels on every load; three-tier caches in DRAM so a hit uses only Channel B.](Report/figures/deployment_tiers.png)

## Step 1 — white-box characterization (`Expert_profiling/`)

On a known model (Mixtral-8x7B, AWQ4) with full visibility: what the side channel physically measures (expert **load speed**, set by the file's physical placement on the SSD), and how the three-tier offload path signs each channel. Output: a transferable set of load-timing regularities, frozen into `Transfer eva/common/arch_rules.py`.

## Step 2 — cross-model recovery (`Transfer eva/`)

Apply the frozen rules to unseen models and push the chain to attacker-only probes.

- **`crossmodel/`** — the frozen rules blindly infer the architecture of five very different MoE models from load events. One folder per model (`exp1_mixtral … exp5_granite`).
- **`probe_e2e/`** — the same recovery from **only** the attacker's own NVMe/PCIe probe latencies: it reconstructs the load events itself; ground truth is used only for scoring.

### Two evidence levels (A / B)

The two Step-2 settings differ **only in the data source**. In **A** (cross-model verification), the recovery is handed the runtime load events. In **B** (the end-to-end attack), the attacker sees only its own co-located probe latencies and must *reconstruct* the load events before running the identical frozen rules. B is therefore the stricter test — and, unlike A, its result depends on the deployment.

![Two evidence levels: A reads runtime load events; B reconstructs them from attacker probes, then runs the same rules.](Report/figures/evidence_levels_ab.png)

### Results

Cross-model architecture recovery (from load events), across 8–64 experts, top-k 2–8, 0–2 shared experts, MHA/MLA, AWQ4/bf16:

| Model | layers (inf/gt) | experts/layer (inf/gt) | top-k | shared |
|---|---|---|---|---|
| Mixtral-8x7B | 31/32 | 8/8 | 2/2 | none |
| Qwen1.5-MoE-A2.7B | 24/24 | ≥50/60 | 4/4 | 1 |
| OLMoE-1B-7B | 16/16 | ≥57/64 | 8/8 | none |
| DeepSeek-V2-Lite | 26/27 | ≥55/64 | 6/6 | 2 |
| Granite-3.0-3B-A800M | 32/32 | ≥38/40 | 8/8 | none |

Each model is run under two deployments (two-tier SSD→GPU and three-tier SSD→DRAM→GPU); the recovered `L / experts / top-k / shared` are identical across them, so the recovered architecture is intrinsic to the model, not an artifact of caching.

Attacker-only end-to-end (`probe_e2e`, 5 models × 2 deployments, 320 captures): the deployment regime is recovered 320/320, but — unlike the cache-immune oracle-event recovery above — the probe recovery is deployment-dependent. Under **two-tier** (SSD→GPU), exact `L`, top-k and shared topology come out for three of the five models (Mixtral 32/2, Qwen 24/4, DeepSeek 26/6; shared 5/5); OLMoE and Granite stay open because their k=8 per-token bursts merge below the NVMe probe's ~160 µs sampling floor — a probe-resolution limit, not a decoder one. Under **three-tier** (SSD→DRAM→GPU), host-DRAM caching erases the per-layer period, but the decode-phase H2D count stays cache-immune and equals `L·k` (Mixtral 62, Qwen 92, DeepSeek 165 vs. true 64/96/156); taking `L` from cold-start data (the empty-cache phase, which is two-tier-like) then recovers `L`, `k` and shared for the same three large-expert models, while OLMoE and Granite stay at the resolution floor.

## Status and roadmap

**Done (reproducible here).**
- **Step 1** — the channel mechanism (the probe reads expert *load speed*; signal concentrated in deep layers; the H2D load count is cache-immune) pinned down white-box on Mixtral and frozen into `arch_rules.py`.
- **Step 2a** — blind architecture recovery of five MoEs from load events, *identical under both deployments* (the architecture is cache-immune).
- **Step 2b** — attacker-only end-to-end recovery (`probe_e2e`), 5 models × 2 deployments: two-tier exact for 3/5; three-tier recovered for the same 3/5 via the cache-immune H2D count (= `L·k`) plus cold-start `L`; OLMoE and Granite remain at the probe's resolution floor.
- Full, concise, and per-step reports, with figures.

**In progress / next.**
- **Sharper probe (unprivileged).** Fold in the LLC/staging-buffer channel already in `Expert_profiling/src/` and better signal processing to push past the ~160 µs NVMe sampling floor that currently caps the two smallest-expert models (OLMoE, Granite). The attacker stays unprivileged; higher-privilege observables, if any, would be a separate labelled ablation, not the main attack.
- **Defense — scheduling / perturbation.** Break the per-layer load rhythm and add noise to the cache-immune H2D count, then quantify the recovery-accuracy drop against the latency/throughput cost.
- **Cross-hardware validation.** Re-run on a different device / offload runtime to test whether the frozen rules transfer and whether a different sampling floor shifts the small-expert limits.

## Repository layout

```
Expert_profiling/           Step 1 — white-box characterization (known Mixtral)
  experiments/              01 whitebox profiling, 02 cache-regime profiling
  src/                      offload runtime, probes, AWQ packing
  report/                   expert_profiling_report.pdf (+ LaTeX, figures)
  FINDINGS.md  PROJECT_MAP.md  EXPERIMENTS.md  SETUP.md
Transfer eva/               Step 2 — cross-model recovery
  common/                   frozen arch_rules.py, recovery engine, both-deployment driver
  crossmodel/exp1..5/       per-model blind recovery from load events (A)
  probe_e2e/                attacker-only end-to-end: capture → recover → score (B)
  report/                   transfer_report.pdf (+ LaTeX, figures)
Report/                     project-level reports: moe_sidechannel_report.pdf (full) + progress_report.pdf (concise)
  figures/
README.md
```
Per-step detail lives beside each step's code (`Expert_profiling/report/`, `Transfer eva/report/`); the
project-level write-ups are in `Report/`.

## Reproduce

```bash
# Step 1 (read-only analysis; .venv only, no GPU/weights needed)
cd Expert_profiling
.venv/bin/python experiments/01_whitebox_profiling/src/whitebox_profiling.py

# Step 2 (needs GPU + model weights in place; see SETUP.md)
cd "../Transfer eva"
.venv/bin/python common/run_model_both.py <mixtral|qwen|olmoe|granite|deepseek>   # crossmodel
.venv/bin/python probe_e2e/run_sweep.py --prompts 32                              # probe_e2e capture
.venv/bin/python -I probe_e2e/probe_recover.py                                    # probe_e2e recover + score
```

Large regenerable data (model weights, packed expert stores, raw cold-load and probe traces, the probe scratch file) is not tracked; rebuild it following `Expert_profiling/SETUP.md` and `build_artifacts/`. Result summaries, figures, code, and the reports are included.

## Report

- **`Report/moe_sidechannel_report.pdf`** — the full project write-up (goal and threat model, both steps, the A/B evidence levels, per-deployment results, limitations, reproducibility). LaTeX source alongside.
- **`Report/progress_report.pdf`** — a concise, condensed version of the above for a progress update.
- **Per-step detail:** `Expert_profiling/report/expert_profiling_report.pdf` (Step 1, white-box characterization) and `Transfer eva/report/transfer_report.pdf` (Step 2, cross-model recovery + attacker-only end-to-end).
