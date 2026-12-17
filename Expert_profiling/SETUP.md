# SETUP — 环境与外部依赖

本项目（及姊妹项目 `../Transfer eva/`）的**代码与数据是完整导出的**（536 个 trace jsonl、
configs、results 全是真文件），但"**跑起来**"还依赖三类**大体积、非 pip** 的外部资源。导出时
只带了两个项目文件夹，没带这些外部资源，所以在新机器上它们对应的软链会**失效**——这不是代码问题。

> 一键自检：`./setup_env.sh`　｜　重建 venv：`./setup_env.sh venv`　｜　重新指向数据：`relink`（见下）

## 三类外部依赖

| # | 依赖 | 对应软链 / 位置 | 能否本机生成 | 怎么补 |
|---|---|---|---|---|
| 1 | **Python venv** | `.venv` → `Moe_off/.venv` | ✅ 可重建 | `./setup_env.sh venv`（装 torch cu130 + requirements） |
| 2 | **预编译探针二进制** | `src/bin/windowed_probe`(.cu, PCIe/H2D)、`clock_echo` | ⚠ 二进制已带出，仅 x86-64 可用；**无源码**，换架构需重编 | 保持随项目带出；x86-64 + CUDA 下可直接用 |
| 3 | **外部大数据** | `artifacts/` 下软链 → `Moe-offload-eva/Moe-offload-mixtral/artifacts/…` | ❌ 不能凭空生成 | `relink` 指到你机上的数据根 |

第 3 类具体包含：
- `artifacts/source_weights`　原始 Mixtral 权重
- `artifacts/expert_store`　重打包、等大的 per-expert 文件（冷加载对象）
- `artifacts/probe_file.bin`　NVMe 探针读的自有文件
- `artifacts/source_metadata`　含 `config.json`（部分旧脚本的真值核对）
- `artifacts/{ab_sessions_v1, datasets/text_type_v2}`　早期会话 / 数据集

## 在新机器上恢复可运行环境

```bash
cd Expert_profiling

# 0) 看现状：哪些就位、哪些缺
./setup_env.sh

# 1) 重建 Python 环境（需网络 + 对应 CUDA）
./setup_env.sh venv
#   .venv 若是失效软链，先确认再重建： FORCE=1 ./setup_env.sh venv

# 2) 把外部数据软链重新指向你这台机上的数据根（“之前的办法”：原样重链，不搬数据）
MIXTRAL_ROOT=/你的路径/Moe-offload-mixtral \
VENV_SRC=/你的路径/.venv \            # 可选；不设则用上一步本地 .venv
  ./setup_env.sh relink

# 3) 复查
./setup_env.sh        # 期望全部 [OK ]
```

`relink` 只重建软链、**不复制数据**；目标仍不存在时会标 `[WARN]`，提醒你那份数据还没到位。

## 能跑 / 不能跑（按依赖就位程度）
- **只有代码 + 数据（当前导出态）**：可读全部 trace/结果/图；纯读的分析（如 `template/analysis_template.py`、
  experiments 01 的分析部分、experiments 02 的 `cache_regime_profile.py`，后者只读自带 JSON）在**装好 venv 后**
  即可跑——不需要 GPU 和外部权重。
- **要重新采集 / 真实推理**：需齐备全部三类依赖（venv + 二进制 + 外部权重 + CUDA GPU）。

## pip 依赖
`requirements.txt` 已覆盖两项目全部 import，无缺失。torch 需按注释单独装（CUDA 轮子），其余
`pip install -r requirements.txt`；`setup_env.sh venv` 已把这两步串好。
