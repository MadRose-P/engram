# Engram 训练卸载

[按时间查阅每轮实验、讨论和决定](HISTORY.md) · [四卡验证与合入计划](SINKHORN_ACTIVITY.md) · [融合验收与权重精度对照](SINKHORN_PRECISION.md)

**12 月 23 日流水改进**　[反向期间更新和后台刷新](SINKHORN_EARLY_OVERLAP.md) · [时序与等待图](validation/overlap-20261223/overlap.png)。六层四卡双表，均步从原跨步流水的 982.07 ms 降到 798.55 ms，接近同场不卸载的 800.67 ms。该原型要求每张表梯度就绪后可以独立提交。

**12 月 23 日第一版流水实验**　[六层双表能隐藏多少 H2D 和 D2H](SINKHORN_OVERLAP.md) · [四卡计时](validation/overlap4.json) · [双卡写回核验](validation/overlap_live2.json)。连续训练且计入末步排空后，跨步流水比串行卸载每步少 195.61 ms，收回约一半的卸载时间差。

**12 月 23 日评审定稿**　[SinkhornMomentum RFC](RFC_SINKHORN_MOMENTUM.md) · [1/2/4 卡与双表实测](SINKHORN_RFC_HANDOFF.md) · [FP8 写回判定](RFC_SINKHORN_MOMENTUM.md#41-实验结果与精度判定) · [显存、时间和归约等待图](validation/rfc-20261223/review.png)

**12 月 23 日三组对照**　[以官方核·不卸载为基线，看双融合和卸载各省多少显存、花多少时间](SINKHORN_PLACEMENT.md) · [一页图](validation/profiling/placement-20261223/comparison.png) · [三份 MindStudio 库](validation/profiling/placement-20261223/mindstudio-placement.zip)

**MindStudio 单表对照**　[跟着 Stream 61 逐块看](SINKHORN_TIMELINE_GUIDE.md) · [收益图](validation/profiling/focus-20261222/overview.png) · [核心时间线和 Memory](validation/profiling/focus-20261222/mindstudio-core.zip) · [实验与显存峰值](SINKHORN_FOCUS.md)

**本轮答疑**　[过筛行为什么多于命中行](SINKHORN_ACTIVITY.md#为什么过筛行比命中行多) · [覆盖率和计时表怎么读](SINKHORN_ACTIVITY.md#覆盖率和计时表怎么读) · [四种方案的显存](SINKHORN_ACTIVITY.md#设备更新和含卸载更新各占多少显存) · [FP8 舍入影响哪项验收](SINKHORN_PRECISION.md#如何向专家确认验收范围)

本项目研究在昇腾 NPU 上训练 DeepSeek-V4.1-Flash 时，如何把 Engram 记忆表和优化器状态放在主机内存里。我们关心这样能省下多少设备显存，以及取数、传输梯度和更新权重分别需要多少时间。

新机四卡双表 PTB 中，与官方核不卸载相比，双融合不卸载把两表更新 P50 从 104.45 ms 降到 78.39 ms，单卡整步张量峰值从 20.23 GB 降到 11.26 GB。再卸载可降到 7.15 GB，但整步从 801.80 ms 增至 1,191.39 ms。默认步长下，官方核路径也复现了 FP32 减法有变化、转为 FP8 后数值不变的现象。

此前四张 Ascend 950DT 的[双表 PTB 训练](SINKHORN_PTB_VALIDATION.md)中，从官方核·卸载换成双融合·卸载，256 步 loss 一致，单卡整步张量峰值从 16.38 GB 降到 7.16 GB。默认配方下 FP8 权重很少改变。另一次[放大更新量的写回对照](SINKHORN_LIVE_UPDATES.md)中，连续 32 步、64 次表更新的权重字节、动量数值和掩码差异均为零。

## 四种方案

名字前半段说明**用哪套核计算**，后半段说明**两步之间把权重 W 和动量 M 存在哪里**。四种方案都在 NPU 上执行同一个 SinkhornMomentum 算法。对照实验的更新输入为 FP8 W、FP32 M 和设备上的 BF16 梯度 G；早期另测的梯度格式在各表单列。

| 统一名称 | 设备更新 | W/M 跨步位置 | 原始数据中的放置 / 模式 |
|---|---|---|---|
| **官方核·不卸载** | DeepSeek 四类核，调用端写回 FP8 | NPU 显存（HBM） | `hbm` / `baseline` |
| **官方核·卸载** | 同上 | 主机内存（DDR），每步整片往返 | `ddr` / `baseline` |
| **双融合·不卸载** | 本项目融合准备和写回 | NPU 显存（HBM） | `hbm` / `fused_prepare_writeback` |
| **双融合·卸载** | 同上 | 主机内存（DDR），每步整片往返 | `ddr` / `fused_prepare_writeback` |

**“官方核”只说明四类设备核的来源。** [DeepSeek 接口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L141)提供动量、行归一化与列统计、卡内列归约、最终方向。[本项目调用端](validation/benchmark_sinkhorn_tilelang.py#L31)补齐全表筛行、跨卡归约、学习率和 FP8 写回。两种卸载方案共用[项目的主机搬运流程](validation/benchmark_sinkhorn_offload_training.py#L26)。因此“官方核·卸载”是本项目搭建的对照，不能称作 DeepSeek 的官方卸载训练实现。

**“双融合”指两个位置。** 第一处合并动量更新和初始行范数，第二处合并最终行归一化和 FP8 写回。中间五轮按需重建方向，复用官方卡内列归约核。[仅融合写回等中间版本](SINKHORN_OFFICIAL_VALIDATION.md#四卡满尺寸稠密更新)、官方 PyTorch 参考、同事版 FP8 全 DDR 和 ActiveRowAdam 各自单列。阅读原始数据时，单看 `baseline` 或 `fused_prepare_writeback` 不能判断是否卸载；还要看放置方式或实验入口。

## 阅读顺序

1. 用「南京长江大桥」理解加入 Engram 前后模型怎样预测下一个词，再用一张小表走完一步卸载训练。[Engram 原理与训练卸载](ENGRAM_EXPLAINED.md)
2. 对照 FSDPTurbo 的代码入口、带教分支的改动和四卡示例配置。[训练代码笔记](CODE_NOTES.md)
3. 从一张三行两列的表推导完整的 Engram 参数更新，对照官方和社区实现。[SinkhornMomentum 公式、源码与测试](SINKHORN_MOMENTUM.md)
4. 对照 TileLang 核、跨卡归约和 FP8 写回，区分单表更新与双表训练的显存峰值。[双融合实现](SINKHORN_FUSED_IMPLEMENTATION.md)
