# Engram 训练卸载

我们在昇腾 NPU 上研究两个问题：**怎样用更少的显存完成一次 SinkhornMomentum 更新？两张 Engram 表仍放不下时，能否把状态放在主机，并让搬运少耽误训练？**

**先读[从 Attention 到 SinkhornMomentum：跟着第 7 行走完一次训练](SINKHORN_WALKTHROUGH.md)**。从猜下一个词开始，手算一行权重怎样更新。准备给专家讲时，再读[交流讲稿](SINKHORN_BRIEFING.md)和[正式 RFC](RFC_SINKHORN_MOMENTUM.md)。

## 四种方案

名字前半段表示**更新核**，后半段表示**两步之间权重 W、动量 M 存在哪里**。四种方案都在 NPU 上执行 SinkhornMomentum。A、B、C 是三组评审对照的固定代号；**C 在评审表中固定为串行卸载**。另一组“官方核·卸载”用于同样卸载时比较两套核。

| 固定名称 | 更新核 | W/M 跨步位置 | 每步 W/M 搬运 | 原始放置 / 模式 |
|---|---|---|---|---|
| A 官方核·不卸载 | DeepSeek 四类核＋调用端写回 | NPU 显存（HBM） | 无 | `hbm` / `baseline` |
| B 双融合·不卸载 | 融合准备＋重建方向＋融合写回 | NPU 显存（HBM） | 无 | `hbm` / `fused_prepare_writeback` |
| C 双融合·卸载 | 融合准备＋重建方向＋融合写回 | 主机内存（DDR） | 每表整片往返 | `ddr` / `fused_prepare_writeback` |
| 官方核·卸载 | DeepSeek 四类核＋调用端写回 | 主机内存（DDR） | 每表整片往返 | `ddr` / `baseline` |

**“官方核”只说明四类设备核的来源。** [DeepSeek 接口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L141)提供动量、行归一化与列统计、卡内列归约、最终方向。[本项目调用端](validation/benchmark_sinkhorn_tilelang.py#L31)补齐全表筛行、跨卡归约、学习率和 FP8 写回。两种卸载方案共用[项目的主机搬运流程](validation/benchmark_sinkhorn_offload_training.py#L26)。因此“官方核·卸载”是本项目搭建的对照，不能称作 DeepSeek 的官方卸载训练实现。

**“双融合”指两个位置。** 第一处合并动量更新和初始行范数，第二处合并最终行归一化和 FP8 写回。中间五轮按需重建方向，复用官方卡内列归约核。[仅融合写回等中间版本](SINKHORN_OFFICIAL_VALIDATION.md#四卡满尺寸稠密更新)、官方 PyTorch 参考、同事版 FP8 全 DDR 和 ActiveRowAdam 各自单列。阅读原始数据时，单看 `baseline` 或 `fused_prepare_writeback` 不能判断是否卸载；还要看放置方式或实验入口。

## 先看哪一组对照

以下均为单机四卡、六层 PTB、两张表。每个数字只与**同一行**的对照相减。峰值指每卡整步已分配张量，GB 按十进制。

| 想回答的问题 | 同场对照 | 整步时间 ms | 峰值 GB |
|---|---|---:|---:|
| 不卸载，换核有多少收益？ | A 官方核·不卸载 → B 双融合·不卸载 | P50：833.35 → 801.80 | 20.228 → 11.259 |
| 用双融合，改成串行卸载的代价？ | B 双融合·不卸载 → C 双融合·卸载 | P50：801.80 → 1,191.39 | 11.259 → 7.153 |
| 都用双融合·卸载，能否少等搬运和刷新？ | 串行卸载 → 反向提前更新＋后台刷新 | 含排空均步：1,183.53 → 798.55 | 7.159 → 7.428 |
| 这个流水与同场不卸载相比如何？ | 双融合·不卸载 → 双融合·卸载（反向提前更新＋后台刷新） | 含排空均步：800.67 → 798.55 | 11.267 → 7.428 |

前两行是[逐步同步的评审实验](SINKHORN_RFC_HANDOFF.md)，后两行是[连续计时的流水实验](SINKHORN_EARLY_OVERLAP.md)。流水各组沿用[固定调度名称和代码键](SINKHORN_EARLY_OVERLAP.md#调度对照表)。默认步长下 30 步均值接近，只能说明这次短测接近持平。提前更新要求每张表梯度就绪后能独立提交；需等全局裁剪或跳步决定时，不能直接沿用。

**正确性另看。** 默认步长下，A 也出现 FP32 减法后数值改变、转回 FP8 后数值不变。三组同条件结果一致，放大步长后也能对齐实际写回。这回答了实现有无额外漏写；产品配方能否有效训练还需单独验收。[写回判定](RFC_SINKHORN_MOMENTUM.md#41-实验结果与精度判定)

## 阅读顺序

1. [跟着第 7 行走完一次训练](SINKHORN_WALKTHROUGH.md)：用一句话理解前向、反向、分片、两种副本、裁剪和写回。需要更多背景时，读[查表与路由](ENGRAM_EXPLAINED.md)。
2. [SinkhornMomentum 公式与手算](SINKHORN_MOMENTUM.md)：先读第 1–3 节，亲手算一遍三行两列；再看[双融合实现](SINKHORN_FUSED_IMPLEMENTATION.md)，理解为什么少三块大矩阵。
3. [评审实验与复现](SINKHORN_RFC_HANDOFF.md)：看 A/B/C、单双表和 1/2/4 卡；[精度专题](SINKHORN_PRECISION.md)解释为什么 loss 相同还不够。
4. [第一版流水](SINKHORN_OVERLAP.md) → [调度对照与长测](SINKHORN_EARLY_OVERLAP.md)：看哪些等待移出了关键路径、不能提前更新时还剩多少收益。
5. [专家交流讲稿](SINKHORN_BRIEFING.md)：试着不看文档，用一行表、三组数回答专家追问。然后读[正式 RFC](RFC_SINKHORN_MOMENTUM.md)：评审范围、接口、验收条件和待决事项。

## 按问题查证据

- **专家要看算子与显存时间线**：[双卡三组对照](SINKHORN_PLACEMENT.md) · [三组 MindStudio 库](validation/profiling/placement-20261223/mindstudio-placement.zip) · [同样卸载时的分段计时](SINKHORN_FOCUS.md) · [读懂 Stream 61](SINKHORN_TIMELINE_GUIDE.md) · [单表原始库](validation/profiling/focus-20261222/mindstudio-core.zip)
- **专家要看权重是否真的在变**：[两组都卸载的 256 步训练](SINKHORN_PTB_VALIDATION.md) · [32 步、64 次写回核对](SINKHORN_LIVE_UPDATES.md) · [命中行与过筛行](SINKHORN_ACTIVITY.md#为什么过筛行比命中行多)
- **要追溯工程入口和实验版本**：[训练代码笔记](CODE_NOTES.md) · [四卡验证与合入计划](SINKHORN_ACTIVITY.md) · [按时间查实验与决定](HISTORY.md)
