# 同一行权重，做了减法为什么还没变

[核对三种方案](SINKHORN_RFC_HANDOFF.md) · [双列流程图](SINKHORN_FUSED_IMPLEMENTATION.md)

在本项目的单位尺度 E4M3FN 下，最小的非零刻度是 0.001953125。旧值若为 0，减去 0.0003，FP32 中已经改变，存为 FP8 时还是数值 0。旧值若为 1，邻近刻度更稀。动量 M 用 FP32 保存的是梯度历史，不保存 W 舍入丢掉的差值。

必须分别看**过筛行数、FP32 减法后的变化、FP8 数值变化、编码字节变化**。例如正零和负零编码不同，数值相同。不要用 loss 曲线相同来代替表状态检查：主干仍能学习。

## 本次如何排除漏写

五次运行分别为官方核·不卸载（TileLang），以及双融合·不卸载、双融合·卸载各使用 TileLang 和 Ascend C。每次独立重建相同初始状态和输入。每个文件内部比较，行数和元素数不混用。

| 六层 PTB | 表步长 | T1 改变元素 | T4 改变元素 | 比较结果 |
|---|---:|---:|---:|---|
| [四卡 36 步](validation/review-20261225-parallel/ptb4.json) | 0.00018 | 0 | 0 | 五次运行一致 |
| [四卡 5 步](validation/review-20261225-parallel/live4.json) | 0.00045 | 8,042 | 7,546 | 五次运行一致 |
| [双卡 5 步](validation/review-20261225-parallel/live2.json) | 0.00045 | 4,123 | 3,799 | 五次运行一致 |

每张表按所有卡求和，比较**末步与初始值**，不能断言中间从未变化。核对逐步平均 loss、末步主干和表 W/M/掩码的全量字节摘要。两种卸载后端还在排空后逐元素检查 BF16 查表副本。放大步长是为让漏写能够暴露，不是推荐配方，不用短诊断报性能。

此前对相同单位尺度规则做过[舍入前观测](https://github.com/MadRose-P/engram/blob/7e2b78703f13968c00df9bbf8580ecc795700c3e/RFC_SINKHORN_MOMENTUM.md#41-实验结果与精度判定)，观察到 FP32 减法有变化而 FP8 数值不变。该观测来自旧适配，**本轮没有把旧适配的 FP32 统计当成新核内部采样**。本轮独立核对了新基线的输出；未发现双融合独有的漏更新。DeepSeek 公开的 finalize 只给方向，实际量化和写回由本项目负责，不能据此推断其内部训练是否停更。

## 两层数值核对

1. [边界驱动](validation/check_sinkhorn_backends.py)用保留显式屏蔽、开启零列保护的旧调用端作数值参照，不参与计时。覆盖阈值附近、等于门槛、全零、零列、不等长尾块、空分片、饱和和所有有限 FP8 编码。分别见[双卡](validation/review-20261225-parallel/edge2.json)、[四卡拆成两组](validation/review-20261225-parallel/edge4.json)。W 字节、M 数值、掩码差异均为 0。另让每个核先处理四个完整批次，再给最后一个批次留 19～25 行，检查不满 16 行的尾块；写回 FP8 前，r、行长度和各核列平方和均与官方核一致。
2. [满尺寸单表](validation/review-20261225-parallel/operator4.json)直接对照新 A 和两种 B，按相同输入在计时外逐元素比较，五档活动率均通过。另有[独立 Ascend C 测试](validation/review-20261225-parallel/native_only.json)：去掉 TileKernels 的搜索路径，B、C 在单卡各跑 5 步，`tilelang_imported=false`；两张表有真实变化且两组一致。

## 仍需产品确认

公开检查点每行 256 个 FP8 值另有 8 个分块尺度。实验先解码再量化到单位尺度，默认没有 FP32 主权重。[初始化代码](validation/validate_sinkhorn_ptb.py#L81) · [历史冻结表与主权重对照](https://github.com/MadRose-P/engram/blob/7e2b78703f13968c00df9bbf8580ecc795700c3e/SINKHORN_PRECISION.md#二为什么加冻结表和-fp32-主权重)。实现输出一致与训练是否有效是两项验收；保留原尺度或增设主权重都要重做内存和吞吐预算。
