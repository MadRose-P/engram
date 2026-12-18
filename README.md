# Engram 训练卸载

[按时间查阅每轮实验、讨论和决定](HISTORY.md) · [四卡验证与合入计划](SINKHORN_ACTIVITY.md) · [融合验收与权重精度对照](SINKHORN_PRECISION.md)

**本轮记录**　[FP8 权重实际改变时，双融合还与官方核组合一致吗？](SINKHORN_LIVE_UPDATES.md) 四卡连续 32 步的 64 次表更新中，权重、动量和掩码的差异均为零。报告包含诊断系数的选择依据、逐步数据和复现命令。

本项目研究在昇腾 NPU 上训练 DeepSeek-V4.1-Flash 时，如何把 Engram 记忆表和优化器状态放在主机内存里。我们关心这样能省下多少设备显存，以及取数、传输梯度和更新权重分别需要多少时间。

已在四张 Ascend 950DT 上完成 [双表 PTB 主机卸载训练对照](SINKHORN_PTB_VALIDATION.md)。相同输入下，双融合版与官方核组合的 256 步 loss 一致，单卡整步张量峰值从 16.38 GB 降到 7.16 GB。这套配置实际发生 FP8 数值变化的表行很少。最新的 [激活率实验、公式对照和 MindStudio 数据](SINKHORN_ACTIVITY.md) 解释了原因，并测量了 80% 和 90% 覆盖率下的开销。

## 阅读顺序

1. 用「南京长江大桥」理解加入 Engram 前后模型怎样预测下一个词，再用一张小表走完一步卸载训练。[Engram 原理与训练卸载](ENGRAM_EXPLAINED.md)
2. 对照 FSDPTurbo 的代码入口、带教分支的改动和四卡示例配置。[训练代码笔记](CODE_NOTES.md)
3. 从一张三行两列的表推导完整的 Engram 参数更新，对照官方和社区实现。[SinkhornMomentum 公式、源码与测试](SINKHORN_MOMENTUM.md)
4. 对照 TileLang 核、跨卡归约和 FP8 写回，区分单表更新与双表训练的显存峰值。[双融合实现](SINKHORN_FUSED_IMPLEMENTATION.md)
