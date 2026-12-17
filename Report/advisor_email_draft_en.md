Subject: MoE Offloading Side-Channel — Progress Update

Dear Professor Liu,

I hope this message finds you well and that you are enjoying the break. I would like to share a brief
update on the project, with a detailed progress report attached, and would very much value your advice.

Progress
- Blind-tested the frozen rule set on new models (incl. Granite, config unseen) — all recover.
- Pushed to a fully end-to-end setting: the attacker uses only its own probes (self-timed NVMe reads
  + PCIe H2D contention), across 5 models x two offload deployments (two-tier SSD->GPU, three-tier
  SSD->DRAM->GPU).
- Recovered blindly: #layers L, experts/layer, top-k, shared-expert presence, and deployment type.

Results (two evidence levels)
- Runtime load events: all 5 models recover L / top-k / shared, identical across deployments
  (cache-immune; E a lower bound). — Table 1.
- Probes only (end-to-end): Mixtral / Qwen / DeepSeek recover under both deployments; OLMoE / Granite
  do not. — Table 2.
- Three-tier: caching erases the per-layer rhythm, so a steady-state trace only gives mixed products;
  the layer count L must be read from cold-start data (empty cache, two-tier-like), then k follows
  (E a lower bound).
- In my view, OLMoE / Granite likely fail because small experts + top-8 pack eight loads/layer below
  the NVMe probe's ~160 us resolution — a probe-resolution limit, not the method (the runtime-event
  chain still recovers both).

Questions — I would be grateful for your thoughts on three points:
1. Building a finer probe (us-level PCIe / memory-bus contention) to beat the ~160 us wall and cover
   small-expert / high-k models — would this be a feasible route? (it concerns the probe-only chain only)
2. A serving-side defense (schedule / perturb expert loads to erase the timing features) — would this be
   worth pursuing?
3. Validating on real hardware (a real GPU + NVMe edge box, or an FPGA / accelerator; unknown generation
   length, concurrency) — do you think this step is necessary?

These are my preliminary thoughts; over the winter break I plan to run further experiments, implement
them, and put together a first draft for you. Thank you very much for your time, and I would greatly
appreciate any guidance you can offer.

Best regards,
Jiahao Huang
