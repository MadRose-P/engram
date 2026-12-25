# 版本与实验口径

**2026-12-25｜当前评审版**　[三种方案](README.md#三种方案)沿用相同的官方核适配和跨步流水。双融合的 TileLang 和 Ascend C 都固定为：中间五轮每次搬入 16 行 G 和新 M，四级缓冲，每行调用一次向量函数。见[双列图](SINKHORN_FUSED_IMPLEMENTATION.md)、[实测与复现](SINKHORN_RFC_HANDOFF.md)、[量化诊断](SINKHORN_PRECISION.md)。

[四卡首次完整窗口](validation/review-20261225/ptb4_shared.json)启动后，监测到其他进程也在使用 2、3 号卡。这轮正常跑完，精度核对通过；正式数据取 4～7 号卡上整组复测的窗口，两轮不混算。

**2026-12-24｜历史对照**　[旧主对照与两种缓冲安排](https://github.com/MadRose-P/engram/blob/3d6fb7cda98d7755db017a2005b21a0a4694b617/SINKHORN_RFC_HANDOFF.md)中，双融合逐行搬入，四卡 TileLang 单表 45.38 → 39.13 ms，六层双表均步 805.12 → 793.09 ms。另一次 Ascend C 实验每块搬 16 行、双缓冲、一次向量函数循环算整块，五轮为 12.06 ms。该实验同时改变了缓冲和列累加值的保存方式。

[六档搬运探索与原始脚本](https://github.com/MadRose-P/engram/blob/3d6fb7cda98d7755db017a2005b21a0a4694b617/SINKHORN_FUSED_IMPLEMENTATION.md#一次搬-16-行是-16-行一起算吗)固定四级缓冲和逐行计算，只比较 1、2、4、8、16、32 行。四卡稠密时 16 → 32 行，TileLang 五轮几乎不变，Ascend C 约少 0.10 ms；G/M 缓冲翻倍，故两种实现共同选 16 行。复查请使用[当时的代码及数据](https://github.com/MadRose-P/engram/tree/3d6fb7cda98d7755db017a2005b21a0a4694b617/validation)。

**旧口径到此为止。** 旧调用端曾整片改写被筛掉的 A，且在 finalize 后分四个任务更新权重。新基线只使用零行缩放并融合方向之后的写回，少了一整片 FP32 权重工作张量。旧适配计时、按反向到达顺序提前提交的实验、旧机配置和探索笔记均不参与当前结论。

- [此前的完整研发记录及原始提交索引](https://github.com/MadRose-P/engram/blob/7e2b78703f13968c00df9bbf8580ecc795700c3e/HISTORY.md)
- [此前的文档、复现脚本与数据快照](https://github.com/MadRose-P/engram/tree/7e2b78703f13968c00df9bbf8580ecc795700c3e)

复查历史数字请使用对应提交的代码。当前基准入口是 `validation/benchmark_sinkhorn_backends.py` 和 `validation/benchmark_sinkhorn_overlap.py`；旧脚本中的 `baseline` 不是当前评审基线。
