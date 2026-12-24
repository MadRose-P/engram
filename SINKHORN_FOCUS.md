# 用 MindStudio 看 SinkhornMomentum 的收益

[Timeline 实操：按 Task ID 逐块看写回、准备、五轮归一化和拷贝](SINKHORN_TIMELINE_GUIDE.md) · [同尺度时间线读图卡](validation/profiling/focus-20261222/timeline-guide.png)

本页固定比较**官方核·卸载 → 双融合·卸载**。两边输入相同，都用主机查表副本，逐表整片搬运 W/M；计时只截取从动量准备到 FP8 写回的设备段。[12 月 23 日三组对照](SINKHORN_PLACEMENT.md)以官方核·不卸载为基线，单独测量双融合与卸载带来的变化。

**先打开[核心对照包](validation/profiling/focus-20261222/mindstudio-core.zip)，搜 `Engram/03_writeback`。** 同一份 PTB 梯度下，官方核·卸载换成双融合·卸载，单表设备更新从 **51.82 降到 38.93 ms**。其中写回省了 10.83 ms，贡献最大。rank 0 更新时的张量峰值从 **16.38 降到 7.15 GB**。两组都卸载，差异来自换核。24.9% 是设备更新耗时降幅，不能用作整步训练加速比。

![三段时间、单表分配曲线和完整训练步整卡占用](validation/profiling/focus-20261222/overview.png)

## 一、怎样看，不用在整步里找算子

旧四卡包把前后向、两张表、AdamW 全放进同一条时间线，单份有约 9,900 个计算任务。12 月 22 日重采只录双卡训练中 rank 0 的一次更新。两包独立，**看算子只下载第一个**。

| 看什么 | 入口 | 对齐方法 |
|---|---|---|
| 核心差异，约 126 KiB | [核心包](validation/profiling/focus-20261222/mindstudio-core.zip) | Timeline 搜 `Engram/01_prepare`，从两边标记起点各看约 60 ms；再分别放大 `02_balance_x5`、`03_writeback`。Memory 里看同一窗口的 PTA Allocated |
| W/M 进出显存，约 146 KiB | [单表卸载包](validation/profiling/focus-20261222/mindstudio-layer.zip) | 从 `Engram/stage_W_M_H2D` 到 `Engram/refresh_BF16_lookup`，含 `SinkhornMomentum`、`commit_W_M_D2H`。在 Memory 看中间的峰值和回落 |
| 完整训练步的显存 | [概览图第三幅](validation/profiling/focus-20261222/overview.png) · [原始采样](validation/profiling/focus-20261222/step_memory.json) | 同一时间尺度，前后向、层 1、层 4、主干更新。只采显存，不把整步算子塞进前两个包 |

解压后，分别导入 `baseline`（官方核·卸载）和 `fused_prepare_writeback`（双融合·卸载）下面的 `*_ascend_pt/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_0.db`。两份文件同名，应保留各自目录。图中 GB 按十进制；若界面按 MiB 显示，可直接核对字节数。

## 二、为什么更快，哪里反而变慢了

| 核心包标记 | 官方核·卸载 | 双融合·卸载 | 双融合耗时变化 | 在设备任务中看什么 |
|---|---:|---:|---:|---|
| `01_prepare` | 6.37 ms | 2.93 ms | −3.43 ms | 动量核后原有的 `LinalgVectorNorm` 和整表 `MaskedFill` 消失；`momentum_norm_kernel` 直接输出行范数，阈值仍在调用端算 |
| `02_balance_x5` | 31.90 ms | 33.24 ms | +1.33 ms | 五次 `step` 换为 `recompute_step_kernel_kernel`，用梯度和动量重建方向，还要保护零列。卡内列归约和五次列 AllReduce 都在 |
| `03_writeback` | 13.58 ms | 2.75 ms | −10.83 ms | `finalize → Cast → Axpy → ClipByValue → Cast` 变成一次 `writeback_kernel`，在核内完成最终归一化、减更新量、裁剪和 FP8 写回 |
| **设备更新全段** | **51.82 ms** | **38.93 ms** | **−12.90 ms** | 从动量准备到 FP8 写回完成，含一次阈值和五次列 AllReduce，排除 W/M 往返、CPU 刷新和梯度准备 |

差值用未舍入值计算。关闭 profiler，每种预热 2 次，再交替先后顺序各测 10 次；用 NPU Event 在同一流标记边界，中间不等待。每次每项取两卡较大值，再取中位数，全段直接量首尾。**不要相加分段中位数，也不要把录制时的 CPU 标签宽度当成表中时间。** 核心包为了对齐人眼看到的三段，在边界同步设备；单表卸载包沿用异步下发，CPU 刷新标签还含等待回传。两包都只用来定位。

为什么双融合反而有 48 个计算任务，官方核只有 40 个？双融合在每轮多了小向量的零列判断、取反和掩码操作，换掉的是读写整张表的大任务。两份核心库的主要 TileLang 调用都是 12 次。比较写回那一段的长度比数任务更有用。

## 三、显存为什么少了 9.23 GB

看核心包的 **Memory → PTA → Allocated**。以 rank 0 为例，进入核心时两组已有 7.106 GB，包括主干、两份梯度以及上卡的 W/M。它是这次训练进程的张量总量。按单表分片计算，一块 FP32 矩阵是 `3,000,320 × 256 × 4 = 3,072,327,680` 字节。

- **官方核·卸载**：[准备阶段](validation/benchmark_sinkhorn_tilelang.py#L31)分配一整片 `base`，约在标记起点后 3.90 ms，曲线升到 10.18 GB。写回时约在 45.54 和 49.25 ms 又分配 `direction` 和权重的 FP32 副本。三块同时存在，峰值 16.378 GB。可在 `OP_MEMORY` 里按上述字节数找到三条 `aten::empty_strided`，变量名结合分配位置和调用代码判断。
- **双融合·卸载**：[更新代码](validation/sinkhorn_tilelang_update.py#L32)按需重建方向，只保留行范数、缩放、列统计等辅助数据。核心包里同尺寸的额外分配为 0，峰值 7.149 GB。三块本身共 9.217 GB，其余差额来自小张量及分配粒度。
- **卸载做了什么**：换到单表卸载包。两组从约 3.265 GB 起，W/M 上卡都增加约 3.840 GB。更新结束后均回到约 3.268 GB，比起点多 3,000,320 字节的返回掩码。两组都要传 W/M，双融合省的是更新期间的临时空间。框架可在设备执行结束前就登记张量释放，释放时间不能当作 D2H 完成时间。

整步显存另看第 11 步，各自从相同种子开始训练，预热 10 步。两组 loss 都是 7.7792816。以下是三种不同口径：

| 第 11 步完整训练窗口 | 官方核·卸载 | 双融合·卸载 | 含义 |
|---|---:|---:|---|
| 单卡已分配峰值 | 16.382 GB | 7.153 GB | 框架分配计数器，取两卡较大值，含两层依次更新 |
| rank 0 分配器预留 | 16.651 GB | 7.434 GB | `memory_reserved`，含已释放但留作复用的缓存 |
| rank 0 整卡已用 | 18.116 GB | 8.899 GB | `mem_get_info` 的总量减可用量，含框架以外的设备占用，不能全部归到张量上 |

**预热后整卡曲线接近平线是实测结果。** 两组分别采了 482 和 475 个点，间隔中位数约 2.48 和 2.45 ms，整卡和预留量在各自采样点均未变。张量分配则有很短的尖峰；官方核·卸载第 11 步的轮询只捕捉到 10.22 GB。第 12 步核心库中三块大张量同时存活仅约 0.16 ms。判断峰值用分配事件和峰值计数器，不能用轮询最高点。整步曲线只用于观察显存，两次单步长度不能用于估算整步加速。

## 四、采集条件和复核

四卡排队期间，卡池多张卡持续处于回收状态，本轮使用两张 Ascend 950DT。沿用[六层主干、层 1 和 4、PTB 及检查点初始化](SINKHORN_ACTIVITY.md#四卡-ptb-训练中实际发生了什么)。每卡每表分片大小同旧四卡，双卡合计每表 6,000,640 行，每步 1,024 个目标词。全表大小、哈希空间、每步输入量和通信规模均不同，不能与旧四卡做跨组差值。

第 12 步在双融合·卸载训练的反向和梯度归并后，固定层 1 的旧 W/M 和 BF16 梯度。每次从相同主机状态重新上卡。两套核心和两套含卸载路径共四次回放，每卡分别对比 W、M、掩码的全量字节摘要，均一致。两卡分别过筛 16,671 和 22,206 行。主干、损失和另一张表都不进时间线。[每卡样本与摘要](validation/profiling/focus-20261222/samples.json) · [数据库统计和事件](validation/profiling/focus-20261222/summary.json)

四份原生库均通过 SQLite 完整性和压缩包校验。每份有 1 次标量和 5 次 256 元素 AllReduce；12 次主要核调用都有正的 Vector、Scalar、MTE2、MTE3 计数。核心包分别有 148、166 条 PTA 事件，单表卸载包为 154、172 条。核心库峰值与 rank 0 的十次独立计数全都吻合。采集器提示有未闭合记录；逐库检查，只有 `aten::gt` 返回的 3,000,320 字节掩码在窗口结束时仍存活，大张量均有释放记录。服务器没有运行 MindStudio 图形界面，以上检查基于导出的数据库。

## 复现

使用[固定版本环境和数据](SINKHORN_ACTIVITY.md#复现)。本机只在 Python 搜索路径中显式加入 FSDPTurbo、TileKernels 和对应 TileLang 依赖，避免自动导入无读取权限的可选 CANN 插件。设置 `PTB_DATA`、`DS_CHECKPOINT`、新的 `OUT` 和中文字体文件 `CJK_FONT`；画图需 Pillow。先查本机卡池规则和租约。

```bash
npu-run status
npu-run submit 2 --minutes 15 -- torchrun --standalone --nproc-per-node=2 \
  validation/profile_sinkhorn_focus.py --ptb "$PTB_DATA" \
  --checkpoint "$DS_CHECKPOINT" --output "$OUT"
python3 validation/summarize_sinkhorn_focus.py "$OUT" "$OUT/review"
python3 validation/plot_sinkhorn_focus.py "$OUT/review" "$CJK_FONT"
```

[采集入口](validation/profile_sinkhorn_focus.py) · [检查与打包](validation/summarize_sinkhorn_focus.py) · [出图](validation/plot_sinkhorn_focus.py)
