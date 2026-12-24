# 版本与实验口径

**2026-12-24｜当前评审版**　只使用[三种方案](README.md#三种方案)。基线为不改 DeepSeek 四类核的优化适配，单槽跨步流水是卸载候选。新增可独立调用的手写 Ascend C 版本。主实验对齐中间搬运粒度，16 行搬运单列。对照见[双列图](SINKHORN_FUSED_IMPLEMENTATION.md)、[实测与复现](SINKHORN_RFC_HANDOFF.md)、[量化诊断](SINKHORN_PRECISION.md)。

**旧口径到此为止。** 旧调用端曾整片改写被筛掉的 A，且在 finalize 后分四个任务更新权重。新基线只使用零行缩放并融合方向之后的写回，少了一整片 FP32 权重工作张量。旧适配计时、按反向到达顺序提前提交的实验、旧机配置和探索笔记均不参与当前结论。

- [此前的完整研发记录及原始提交索引](https://github.com/MadRose-P/engram/blob/7e2b78703f13968c00df9bbf8580ecc795700c3e/HISTORY.md)
- [此前的文档、复现脚本与数据快照](https://github.com/MadRose-P/engram/tree/7e2b78703f13968c00df9bbf8580ecc795700c3e)

复查历史数字请使用对应提交的代码。当前基准入口是 `validation/benchmark_sinkhorn_backends.py` 和 `validation/benchmark_sinkhorn_overlap.py`；旧脚本中的 `baseline` 不是当前评审基线。
