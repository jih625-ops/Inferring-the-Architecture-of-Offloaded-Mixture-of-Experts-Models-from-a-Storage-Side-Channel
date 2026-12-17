# experiment NN — <名字>

**假设**：<一句话，这个实验要证实/证伪什么>
**数据**：L.. × E.. × N repeat；信道 <nvme/pcie/ssd/staging/load>；来源 <root 原始 / 独立重采>
**判据**：<什么数字算成立，如 两簇(fast/slow)可分度 >0.8；置换对照 ≈ chance(1/8)>

## 方法
- 脚本：`src/<name>.py`（从 template 复制）
- 特征：<每 (layer,expert) 取什么指标>
- 模型/统计：<RandomForest / ANOVA / 相关 ...>，CV：<GroupKFold by repeat ...>

## 结果
- <核心数字>
- 图：`figures/<name>.png`

## 对照 / 已知边界
- 置换对照（打乱标签）：<≈chance 则无泄漏>
- 已排除的混杂：<文件大小 / extent 位置 / 采集顺序 / GPU 槽位 ...>
- caveat：<选择偏置 / 乐观估计 / 未做的增强（如 drop_caches 需 root）>
