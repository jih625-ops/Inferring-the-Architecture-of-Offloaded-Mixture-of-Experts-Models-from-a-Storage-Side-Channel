# Transfer eva — 运行手册（给新模型加一条实验）

跨模型架构指纹：只凭 offloaded 推理的加载时序，盲推断未知 MoE 的架构。
四个模型共用**冻结**的 `common/arch_rules.py`。

## 环境 / 复用
- venv / artifacts / Mixtral 基础设施均软链自 `../Expert_profiling`（见 `common/`）
- `common/arch_rules.py` 是冻结的统一规则：**加新模型不要改它**；若非改不可，四个实验都要重跑回归
- 命令在 `Transfer eva/` 下执行

## 加一个新模型 = 5 步（照 exp2_qwen 的样子）
```
expN_yourmodel/
├── src/
│   ├── download_*.py              ① 下权重 → model_src/
│   ├── pack_*.py                  ② 拆 expert、重打包到 NVMe → expert_store/ + layout.json
│   ├── your_runtime.py            ③ 移植 offload runtime（暴露 run_ids + record_oracle）
│   ├── collect_inference_trace.py ④ 跑真实推理，记加载事件 → results/inference_trace.json
│   └── infer_architecture.py      ⑤ 调 arch_rules 盲推 → results/arch_inference.json
├── model_src/config.json          （仅第⑤步核对真值用）
├── expert_store/layout.json
├── results/ , figures/
└── NOTES.md                       盲推 vs 真值表 + 已知边界
```
起步：`cp -r template expN_yourmodel/src_tmpl`，把 `0X_*_template.py` 改名为对应脚本，按文件头 TODO 填。

## 运行顺序
```bash
cd "Transfer eva"
.venv/bin/python expN_yourmodel/src/download_*.py
.venv/bin/python expN_yourmodel/src/pack_*.py
.venv/bin/python expN_yourmodel/src/collect_inference_trace.py
.venv/bin/python expN_yourmodel/src/infer_architecture.py
.venv/bin/python common/compare_models.py          # 四模型汇总对比
```

## 关键注意
- **带宽标定**：`infer_architecture.py` 的 `BANDWIDTH` 是目标 NVMe 的物理常数，须隔离单文件读独立标定
- **位宽先验**：`derive_ffn` 要 `bit_width`（bf16=16 / AWQ4=4）+ 量化元数据开销（`META_OVERHEAD`）
- **gpu_capacity=1**：采集时设小，放大未命中 → 更多可观测加载
- **规律两条路径（层数）**：有 shared → 大加载当 per-layer 信标直接数；无 shared → 按 decode 步分段数
- **已知边界清单**（写进 NOTES）：dense 层侧信道不可见（只算 MoE 层）；大而不均衡池 experts/层为下界；
  expert 字节 ±10%；标签只验证、推断不用

## 权限 / 威胁模型
- 全程**不需要 root**；推断只吃 加载事件 + 带宽常数 + 位宽先验，**不读权重/代码**，config 仅核对
- 当前加载时序取自 runtime instrumentation（白盒可观测），非无权限探针端到端重建
