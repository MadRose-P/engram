# 版本与实验口径

**2026-12-25｜当前评审版**　双融合中间五轮每次搬 16 行，每个满块调用一次向量函数，最多 16 行一起开方和求倒数，列平方和仍按行序累加。见[实现图解](SINKHORN_FUSED_IMPLEMENTATION.md)和[三种方案完整对照](SINKHORN_RFC_HANDOFF.md)。

**计算粒度如何选。** 单卡、单表、3,000,320 行 × 256。固定搬入 16 行、四级缓冲、256 行分工。每档预热 5 次，轮换顺序测 48 次。下表是五轮合计设备 P50（ms）。稠密为 100% 非零梯度、100% 过筛；历史为约 0.06% 非零梯度、7.5% 过筛。

| 调用及计算安排 | TileLang 稠密 | TileLang 历史 | Ascend C 稠密 | Ascend C 历史 |
|---|---:|---:|---:|---:|
| 原实现：每行一次调用 | 26.920 | 26.919 | 22.554 | 22.553 |
| 每块一次调用，内部逐行 | 11.195 | 11.191 | 10.800 | 10.799 |
| 每块一次调用，每组 2 行 | 11.736 | 11.736 | 10.855 | 10.852 |
| 每块一次调用，每组 4 行 | 26.714 | 26.712 | 26.533 | 26.530 |
| 把 2 行的开方和除法合成一组 | 12.559 | 12.558 | 11.875 | 11.877 |
| 把 16 行的开方和除法合成一组 | 6.333 | 6.332 | 6.292 | 6.294 |

第一行到第二行包含减少向量函数调用和片上存取的收益。只展开 2 或 4 行，仍按行做开方、除法，没有稳定收益。最后一行把 16 个平方和放到同一向量，开方和求倒数各做一组，同时复用 UB 中 M 的位置保存 X；性能来自整套计算安排，不能全归给一条指令。每组 8 行时，两种实现编译器均报告向量函数栈需求 12,192 B，超过 6,144 B 限制，未计时。各可运行档位均对照官方核检查 10 种尾部长度及整表结果。[原始样本](validation/review-20261225-parallel/interleave.json) · [片上空间核算](validation/review-20261225-parallel/ub.zip)

四卡单表使用[第一个完整窗口](validation/review-20261225-parallel/operator4.json)。该次仅在首次通信初始化前记录到其他进程；[独立复测](validation/review-20261225-parallel/operator4_repeat.json)的稠密单表 P50 与它相差不到 0.03 ms。复测只用于核对，不合并计时。

[两卡第二个完整窗口](validation/review-20261225-parallel/ptb2_repeat.json)与[第一个窗口](validation/review-20261225-parallel/ptb2.json)逐步 loss 和末步状态摘要一致。两次运行均在第一个模型开始构建前短暂观察到同卡进程；主表使用第一个窗口，不合并或逐项挑选。

**2026-12-25｜上一版**　[三种方案](README.md#三种方案)沿用相同的官方核适配和跨步流水。双融合的 TileLang 和 Ascend C 都固定为：中间五轮每次搬入 16 行 G 和新 M，四级缓冲，每行调用一次向量函数。见[当时的代码和数据](https://github.com/MadRose-P/engram/tree/26656eac8062b27219215089538e95b7da526504)。

[四卡首次完整窗口](validation/review-20261225/ptb4_shared.json)启动后，监测到其他进程也在使用 2、3 号卡。这轮正常跑完，精度核对通过；正式数据取 4～7 号卡上整组复测的窗口，两轮不混算。

**2026-12-24｜历史对照**　[旧主对照与两种缓冲安排](https://github.com/MadRose-P/engram/blob/3d6fb7cda98d7755db017a2005b21a0a4694b617/SINKHORN_RFC_HANDOFF.md)中，双融合逐行搬入，四卡 TileLang 单表 45.38 → 39.13 ms，六层双表均步 805.12 → 793.09 ms。另一次 Ascend C 实验每块搬 16 行、双缓冲、一次向量函数循环算整块，五轮为 12.06 ms。该实验同时改变了缓冲和列累加值的保存方式。

[六档搬运探索与原始脚本](https://github.com/MadRose-P/engram/blob/3d6fb7cda98d7755db017a2005b21a0a4694b617/SINKHORN_FUSED_IMPLEMENTATION.md#一次搬-16-行是-16-行一起算吗)固定四级缓冲和逐行计算，只比较 1、2、4、8、16、32 行。四卡稠密时 16 → 32 行，TileLang 五轮几乎不变，Ascend C 约少 0.10 ms；G/M 缓冲翻倍，故两种实现共同选 16 行。复查请使用[当时的代码及数据](https://github.com/MadRose-P/engram/tree/3d6fb7cda98d7755db017a2005b21a0a4694b617/validation)。

**旧口径到此为止。** 旧调用端曾整片改写被筛掉的 A，且在 finalize 后分四个任务更新权重。新基线只使用零行缩放并融合方向之后的写回，少了一整片 FP32 权重工作张量。旧适配计时、按反向到达顺序提前提交的实验、旧机配置和探索笔记均不参与当前结论。

- [此前的完整研发记录及原始提交索引](https://github.com/MadRose-P/engram/blob/7e2b78703f13968c00df9bbf8580ecc795700c3e/HISTORY.md)
- [此前的文档、复现脚本与数据快照](https://github.com/MadRose-P/engram/tree/7e2b78703f13968c00df9bbf8580ecc795700c3e)

复查历史数字请使用对应提交的代码。当前基准入口是 `validation/benchmark_sinkhorn_backends.py` 和 `validation/benchmark_sinkhorn_overlap.py`；旧脚本中的 `baseline` 不是当前评审基线。
