# 01 · 白盒 per-expert profiling（全 32 层）

**问题**：每个 expert 的 trace 长什么样？哪些 expert 可区分、信号的物理根源在哪？

**数据**：主数据集（顺序批次）`<项目根>/L**/E*`，32 层 × 8 expert × 20 repeat，4 信道。

**运行**：`.venv/bin/python src/whitebox_profiling.py`
→ `results/whitebox_summary.json`、`figures/`（每信道热图 + 整体图 + 机制图）

**关键结论**（详见项目根 `FINDINGS.md`）：
- **NVMe 探针信号 = expert 加载速度的代理**（信号层 |corr(load,nvme_p99)| ≈ 0.9–1.0）——探针量的是
  "这次加载多快"，不是"expert 是谁"。**这条是接到第二步的核心规律。**
- **冷加载前提**：第一步每次 load 前 `reset(gpu+host)` 清缓存、且走 O_DIRECT（绕过 page cache），所以每次都真读 NVMe。
- 正因如此信号**落在 NVMe 信道**（load / nvme / 部分 ssd）；H2D 搬运是恒定 87.28 MB → PCIe 不随载速变化、LLC 全程噪声
  （测量条件所致）；若命中缓存无 NVMe 读则无此信号 → 第二步带缓存时改用缓存免疫的 H2D 计数。
- 信号强弱随层变化：**深层（L17–L31 + 早期 L10–L12）**明显、L26 塌陷、早/中层无信号。
- **放置决定快慢**：加载快慢由各 expert 文件在 SSD 上的**物理放置**决定（文件大小全同 87.28 MB、extent 位置/GPU
  槽位已排除）。第二步据此把加载时序用于架构恢复（计数/大小/拓扑）。
- 方法学修正：旧 ANOVA 为伪重复；per-repeat 重算后仅深层显著。
