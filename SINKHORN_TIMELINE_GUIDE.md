# MindStudio 实操：从 Stream 61 看懂这次双融合

**图中的 A、B、C 是三个观察位置，分别指写回、准备和五轮归一化。** 每个位置都比较官方核·卸载与双融合·卸载。下文用“图 A / 图 B / 图 C”指位置；[评审实验](SINKHORN_RFC_HANDOFF.md)中的 A/B/C 才是三种训练方案。

先做一个能当场核对的动作：在[核心包](validation/profiling/focus-20261222/mindstudio-core.zip)的两份库里，分别找 `sinkhorn_finalize` 和 `writeback_kernel`。**前者后面还跟着四个大任务，后者直接结束。** 从这五块变一块开始看，最容易理解双融合省了什么。

下面按原始任务的开始和结束时间重画。每对横条的左端都对齐到该段第一个设备任务，组内共用刻度，组间刻度不同。块内为单核耗时，右边为整段跨度，单位 ms。颜色是为了辨认任务自行标注的。图中的编号和时长只对应 **12 月 22 日双卡 PTB 第 12 步、层索引 1、rank 0**，不要拿去旧四卡包里找。

[打开大图](validation/profiling/focus-20261222/timeline-guide.png) · [正式计时和显存概览](validation/profiling/focus-20261222/overview.png) · [实验设置、原始样本与复现](SINKHORN_FOCUS.md)

![按同一尺度逐段对齐的 Stream 61：写回、准备、五轮和搬运](validation/profiling/focus-20261222/timeline-guide.png)

## 一、先把两边对齐

1. 解压核心包，分别导入 `baseline`（官方核·卸载）和 `fused_prepare_writeback`（双融合·卸载）下的 `*_ascend_pt/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_0.db`。两份库同名，保留各自目录。先固定官方核·卸载在上或左，双融合·卸载在下或右。如果分开查看，保持两边横轴显示的毫秒数相同。
2. 在 Timeline 里先保留 **Python、Ascend Hardware、Communication** 三组。搜 `Engram/03_writeback`，在 Python 找到这段标记；然后沿时间轴往下找 **Ascend Hardware → Stream 61**。如果版本的分组名不同，直接搜设备核名，点开结果看 Stream ID、Task ID 和 Duration，选择 Stream ID 为 61 的设备任务。标记是路标，`aten::`、Enqueue、Dequeue 和 CANN API 是调用或下发，别把它们和设备任务重复相加。
3. 先把两个视窗都调到约 **16 ms**，分别把两边写回首个设备任务靠左。不要让两边各自把选中任务铺满窗口。放大后记下第一块的开始时间和最后一块的结束时间，**跨度 = 最后一块的开始时间 + 它的 Duration − 第一块的开始时间**。如果显示的是 µs，除以 1,000 得 ms。不要用不同文件的绝对时间戳相减。

找不到某段时，用这张表。以**各自库的 `Engram/01_prepare` 左边缘**为 0，表内给出 Stream 61 的首个计算任务开始到末个计算任务结束。不是从整个文件开头算。Task ID 只标首尾，中间会穿插其他流或同步任务。

| 依次查看 | 官方核·卸载：相对时间 / Task ID | 双融合·卸载：相对时间 / Task ID | 建议横轴 |
|---|---|---|---|
| 图 A 写回 | 45.652–59.788 ms / 266295–266299 | 39.696–42.442 ms / 266421 | 16 ms |
| 图 B 准备 | 4.114–10.132 ms / 266212–266229 | 2.268–5.042 ms / 266326–266340 | 7 ms |
| 图 C 五轮 | 10.432–42.317 ms / 266230–266294 | 5.953–39.242 ms / 266341–266420 | 35 ms |

## 二、图 A：先看写回，为什么必须选五块

在官方核·卸载里搜 `engram_sinkhorn_finalize_kernel_asc_kernel`。选中后向右沿 **同一行** 连看五块。直接搜 `Cast` 也会找到准备阶段的小转换，认准末尾的 Task ID。

| Task ID | 搜索关键词 | 本次 Duration | 它做了什么 |
|---|---|---:|---|
| 266295 | `sinkhorn_finalize` | 7,144.7 µs | 做最后一次行归一化和缩放，把更新方向写成一整片 FP32 张量 |
| 266296 | `aclnnInplaceCopy_Cast` | 1,309.0 µs | 把旧权重从 FP8 转成 FP32 |
| 266297 | `aclnnSub_Axpy` | 2,705.8 µs | 用 FP32 计算旧权重减去更新系数乘方向 |
| 266298 | `aclnnClamp_ClipByValue` | 1,825.0 µs | 将结果裁剪到 [−448, 448] |
| 266299 | `aclnnInplaceCopy_Cast` | 1,151.0 µs | 将 FP32 结果转成 FP8 写回权重 |
| 双融合·卸载 266421 | `writeback_kernel` | **2,745.9 µs** | 分块重建方向，在片上完成上述五项工作，写出最终 FP8 权重 |

对应[官方核·卸载调用端](validation/benchmark_sinkhorn_tilelang.py#L65)和[双融合·卸载写回核](validation/sinkhorn_tilelang_recompute.py#L170)。只拿 `finalize` 去比，一个终点是“方向已生成”，另一个是“权重已更新”，工作量不同。要把终点都对齐到 FP8 已写回：本条 trace 是 **14.136 → 2.746 ms**。融合减少了中间结果在显存中的落地和重新读入，并非省掉学习率、裁剪或精度转换。

## 三、图 B：再看准备，过筛还在不在

搜 `Engram/01_prepare`，对齐下面两边第一块大任务。先看毫秒级的长条，再放大到几十微秒看阈值。

- **官方核·卸载**：`engram_sinkhorn_momentum_kernel_asc_kernel`（266212，3.083 ms）更新动量并输出整片方向 `base`；`LinalgVectorNorm`（266213，1.058 ms）重读 `base` 求每行范数；经过阈值判断后，`MaskedFill`（266227，1.826 ms）把未过筛行的方向置零。这三块之间还有短任务。
- **双融合·卸载**：`momentum_norm_kernel`（266326，2.731 ms）在更新动量的同时算好行范数，不把整片 `base` 存进显存。未过筛行对应的行缩放为 0，后面直接乘这个缩放，不再单独扫整表置零。[准备核](validation/sinkhorn_tilelang_recompute.py#L217) · [过筛代码](validation/sinkhorn_tilelang_update.py#L66)
- **自己验证**：两边都能找到 `ReduceSum`、一次标量 `hcom_allReduce` 和 `aclnnGtTensor`（266225 / 266338），说明仍按全表阈值筛行。两边本段跨度为 **6.018 → 2.774 ms**。后面在双融合·卸载中仍能搜到 `MaskedFill`；点开第一轮的 266356，只有 **2.73 µs**，处理的是 256 个列缩放值，用于保护零列。别和原来 **1,826 µs** 的整表操作混淆。

## 四、图 C：中间五轮，为什么更慢还能有净收益

搜 `Engram/02_balance_x5`，横轴设为约 35 ms。先数五条长块，再放大第一条末尾。

| 看什么 | 官方核·卸载 | 双融合·卸载 |
|---|---|---|
| 长块关键词 | `engram_sinkhorn_step_kernel_asc_kernel` | `recompute_step_kernel_kernel` |
| 五个长块的 Task ID | 266230、266243、266256、266269、266282 | 266341、266357、266373、266389、266405 |
| 一次长块 | 6.342–6.367 ms | 6.629–6.633 ms |
| 第一轮长块后面 | `step_reduce`（266231，2.54 µs） | 同一个 `step_reduce`（266342，2.98 µs） |
| 五轮首尾跨度 | 31.886 ms | 33.290 ms |

**先看长块。** 官方核·卸载读准备阶段留在显存的方向矩阵；双融合·卸载每轮从 BF16 梯度和更新后的 FP32 动量在片上重建方向，再进行行归一化和列统计。代价是每轮多耗一点时间，收益是跨轮不必保留那块大矩阵。[重建位置](validation/sinkhorn_tilelang_recompute.py#L84)

**再看两块之间。** 放大第一条长块结束附近约 50 µs。两边都有卡内 `step_reduce`，接着到 Communication 看 `hcom_allReduce`，然后回到 Stream 61 看 `Sqrt → Adds → Div` 一类列缩放操作。双融合·卸载另有 `GtScalar / BitwiseNot / MaskedFill`。本段每轮官方核·卸载有 5 个计算任务，双融合·卸载有 8 个；算上首尾，两个库分别为 `10 + 25 + 5 = 40` 和 `7 + 40 + 1 = 48`。多的是小任务，不能用任务总数判断快慢。

**最后核对通信次数。** Communication 下两边都是 6 次 AllReduce：准备阶段一次 1 元素、五轮各一次 256 元素。不要把其他流上的 `EVENT WAIT`、通知等待或同一通信的子任务当成额外 AllReduce。多条泳道可以并行，纵向相加会重复计时。

## 五、D：换到单表卸载包，看为什么整段差距变小

打开[单表卸载包](validation/profiling/focus-20261222/mindstudio-layer.zip)中同名的两个方案目录。这里没有前三个分段标记。搜 `Engram/stage_W_M_H2D` 或 `MEMCPY_ASYNC`，看 **Stream 61**，横轴约 220 ms。你会看到中间夹着同一套核，左右各有一排拷贝。

| 由左至右 | 官方核·卸载 | 双融合·卸载 |
|---|---|---|
| W/M 上卡：15 个 `MEMCPY_ASYNC` | 266433–266447，77.10 ms | 266562–266576，78.97 ms |
| 设备更新：动量首核到 FP8 写回 | 266448–266535，51.54 ms | 266577–266672，38.81 ms |
| W/M 回传：15 个 `MEMCPY_ASYNC` | 266536–266550，76.29 ms | 266673–266687，76.51 ms |
| 第一块上卡到最后一块回传 | 204.93 ms | 194.29 ms |

这张表是**另一份单次录制的设备流**，未包括 CPU 查表副本刷新。两边都要搬整片 W/M，主要缩短的是中间计算段。不能把设备更新快 24.9% 说成卸载流程或整步训练快 24.9%。

特别容易读反的地方：Python 上的 `Engram/SinkhornMomentum` 在这两份库里分别只有 17.63 和 19.67 ms。CPU 在排队下发，设备还在搬数据；随后 `refresh_BF16_lookup` 中的阻塞掩码复制还要等待前面任务完成。**不要据此说双融合设备更新变慢，也不要把整条 refresh 标签当成纯 CPU 刷新耗时。** [异步提交](validation/benchmark_sinkhorn_offload_training.py#L30) · [掩码等待](validation/validate_sinkhorn_ptb.py#L133)

## 六、把时间线和显存、PIPE 对上

**显存：回到核心包看 Memory 的 PTA Allocated。** 在官方核·卸载中按大小找 `aten::empty_strided`，有三条 **2,930 MiB**（每条 3,072,327,680 字节）的分配。第一条对应准备阶段的 `base`，另两条对应写回方向和 FP32 权重副本。相对 `01_prepare` 起点，约 49.25 ms 时三块同时存在，约 49.41 ms 第一块就释放了。放大到 49–50 ms，能理解为什么几毫秒一次的轮询会漏峰。双融合·卸载核心包中这三条都没有。峰值为 **16.38 → 7.15 GB**。分配器登记的是张量生命周期，释放时间不等于设备写回结束时间。

切到单表卸载包时，双融合·卸载也能找到一块 2,930 MiB，这是两边都要上卡的 FP32 动量 M。这里要比 **4 块和 1 块**，不能套用核心包的 3 块和 0 块。看整卡用量与缓存另见[三种显存口径](SINKHORN_FOCUS.md#三显存为什么少了-923-gb)。

**PIPE：先确认工作范围，再解释资源占用。** 这批数据库有 AIV 的 Vector、Scalar、MTE2、MTE3 比例。比如 Task 266295 的 `finalize`，Vector 约 61.0%，MTE2 约 99.8%；Task 266421 的 `writeback_kernel`，分别约 98.0%、82.4%。它们反映各自核里的向量计算和搬入流水活跃程度，各流水可重叠，不应相加，也不能把两个百分比之差说成性能提升。要看核内指令的先后，另开[旧单核流水包](validation/profiling/mindstudio-kernels-pipe-20261218.zip)，看 `01-detail/writeback_kernel/visualize_data.bin`，不要把它的单核时长与本次训练段拼接。

## 七、汇报时该引用哪个数字

| 口径 | 官方核·卸载写回 | 双融合·卸载写回 | 用来回答 |
|---|---:|---:|---|
| Python 的 `Engram/03_writeback` | 17.421 ms | 3.065 ms | 这一段在时间线上在哪里，含下发和同步 |
| 本次核心包 Stream 61 设备任务首尾 | 14.136 ms | 2.746 ms | 哪些设备任务消失了，单次录制看起来多长 |
| 关闭 profiler，10 次独立计时 P50 | **13.58 ms** | **2.75 ms** | 报告中的写回收益 |

[采集时](validation/profile_sinkhorn_focus.py#L84)人为在三个段之间同步设备，方便用标记找核。[正式计时](validation/profile_sinkhorn_focus.py#L62)不做分段同步，每次每项取两卡较大值，再取十次中位数。对外可说：**写回少 10.83 ms，准备少 3.43 ms，五轮多 1.33 ms；单表设备更新全段独立计时从 51.82 到 38.93 ms，减少 24.9%。** 差值使用未舍入值，全段不由各段中位数相加得出。
