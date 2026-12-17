# probe_e2e: 纯攻击者探针的端到端架构恢复(5 模型 × 两部署)

去掉前面各实验借用的 runtime oracle 事件,推断器**只读攻击者自有的** NVMe 随机读 + PCIe H2D 探针延迟,
自己检测加载事件、选干净通道、恢复架构;oracle(受害者真值)**只用于事后评分**。统一恢复器是本目录的
`probe_recover.py`,覆盖全部 5 个模型 × 两种部署(`exp1_mixtral … exp5_granite`,每模型两部署各 32 次、共 320 次)。

最终认定结果见 [probe_recovery_results.md](probe_recovery_results.md)。
单模型(Mixtral)最初实验的方法与结果记录见 [NOTES.md](NOTES.md)(历史文档)。

## 数据隔离

- `capture.py` 仅把探针进程自己的时间戳与延迟写入 `expN_*/attacker/run_*.npz`;带宽标定 `calibration.json`
  也只来自攻击者自有的 CPU→GPU 拷贝。
- 运行时事件、阶段边界、缓存容量、模型真值只写入 `expN_*/oracle/`,仅评分时读取;恢复全程不碰。
- 探针与受害者共用 SSD/GPU,但不读取受害者权重、路由或日志;只知道请求的生成 token 数,不知单次加载时刻。

## 运行

```bash
cd '/home/jih625/桌面/Transfer eva'
# 采集(需本机 GPU、.venv、相邻 Expert_profiling 的权重与探针二进制);--prompts 32 为基准混合
.venv/bin/python probe_e2e/run_sweep.py --prompts 32
# 恢复 + 评分(只读 attacker/,oracle/ 仅用于打分),写出各 expN 的 summary.json 等
.venv/bin/python -I probe_e2e/probe_recover.py
```

恢复结果写到各 `expN_*/{probe_predictions,probe_evaluation,summary}.json` 与顶层 `probe_recovery.json`。

## 结果一句话

regime 判定 320/320;纯探针恢复与部署强相关。**2 级**部署:L·k·shared 精确认定于 Mixtral/Qwen/DeepSeek(3/5,shared 5/5),
OLMoE/Granite 的每 token 专家突发落在 ~160µs `O_DIRECT` 采样下限以下、层周期不可解,为开放项(需更细探针 / 换采集硬件)。
**3 级**部署(规律见 `../../Expert_profiling` Exp02):DRAM 命中抹掉逐层节律、周期法失效,但 decode 段 H2D 计数对缓存免疫=L·k
(Mixtral 62、Qwen 92、DeepSeek 165,真值 64/96/156)、prefill 段 H2D=L·E;L 取自冷启动时的数据(缓存还空)后拆出 k、E,
Mixtral/Qwen/DeepSeek 的 L/k/shared 全部恢复,OLMoE/Granite 仍落在 H2D 分辨率墙下。读 runtime 事件的 crossmodel 恢复则对缓存免疫、两部署一致。
