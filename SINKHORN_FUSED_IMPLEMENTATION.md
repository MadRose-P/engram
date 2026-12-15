# 昇腾 Engram SinkhornMomentum 双融合实现

当前路径是 `fused_prepare_writeback`。它把**动量更新与初始行范数**合并到一个核，把**最终行归一化与 FP8 权重写回**合并到另一个核。中间五轮用 BF16 梯度和已更新的 FP32 动量重建当前行的 Nesterov 方向。贯穿整次更新的大状态仍是权重 W、梯度 G、动量 M。每轮另外保留行缩放、列缩放及归约统计。整个分片的 FP32 方向矩阵无需分配。[调度代码](validation/sinkhorn_tilelang_update.py#L32) · [三个昇腾向量核](validation/sinkhorn_tilelang_recompute.py)

## 从训练步到更新核

以四卡 PTB 双表实验为例。每张表按行分片，当前 rank 的分片为 3,000,320 行 × 256 维。两张表的 W 和 M 在锁页 DDR 中跨步保存，两张表的稠密 BF16 G 在 NPU 上。前向由 FSDPTurbo 按行号路由并从 CPU 查 BF16 权重，反向按 owner 汇总稀疏梯度，再由测试驱动散写进 G。优化器逐层处理，先把本层 W/M 暂存到 NPU，更新结束后传回主机，最后按有效行掩码刷新 BF16 查表副本。阻塞的掩码回传在相同流上排在 W/M 回写之后，CPU 读取的是新权重。主干用独立的 AdamW。[PTB 的状态和梯度入口](validation/validate_sinkhorn_ptb.py#L96) · [W/M 搬运和核调度](validation/benchmark_sinkhorn_offload_training.py#L30) · [整步计时边界](validation/compare_sinkhorn_tilelang_training.py#L124)

~~~mermaid
flowchart TD
    G["NPU 上的 BF16 梯度 G"] --> P["更新 M 并求每行初始范数"]
    DDR["CPU 锁页内存中的 FP8 W 和 FP32 M"] -->|"W/M 上卡"| P
    P --> T["标量 AllReduce，生成保留行掩码"]
    T --> N["每轮重建方向并做行归一化"]
    N --> R["按核、按卡加总列平方和"]
    R --> C["更新 256 维列缩放"]
    C -->|"重复至五轮结束"| N
    C -->|"第 11 次归一化"| F["重建方向，更新并压回 FP8 W"]
    F -->|"W/M 写回主机"| BF["按掩码刷新 BF16 查表副本"]
~~~

## 一张表在官方对照里怎样更新

对照调用 DeepSeek TileKernels 的官方昇腾 momentum、step、step_reduce、finalize 四个核。本项目的 Python 调用方负责全局筛选、HCCL 归约和权重写回。下面用约 300 万行计算逻辑大小，GB 取十进制。[官方核的对照调用](validation/benchmark_sinkhorn_tilelang.py#L31) · [TileKernels 固定版本](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18)

| 阶段 | 官方对照写入 HBM 的内容 | 双融合写入 HBM 的内容 |
| --- | --- | --- |
| 动量准备与筛行 | 原地更新 M，生成约 3.072 GB 的 FP32 初始方向 A。框架读 A 算行范数，再按掩码把被过滤的行清零 | 原地更新 M。每行只写一个 FP32 范数，约 12 MB。用行缩放承载掩码 |
| 五轮行列归一化 | 每轮读 A，更新行缩放，写各向量核的列平方和 | 每轮读 G 和 M，在片上重建 A，更新行缩放，写各向量核的列平方和 |
| 最终归一化与更新 | finalize 核写约 3.072 GB 的 FP32 最终方向。框架把 W 转成约 3.072 GB 的 FP32 张量，再更新、限幅并写回 FP8 | 片上完成最后一次行归一化、权重更新、限幅和 FP8 转换，直接覆写 W |

官方调用里，初始 A 还活着时，最后一段会同时持有 FP32 最终方向和 FP32 权重工作张量。三个矩阵各约 3.072 GB，合计约 9.216 GB，解释了 PTB 整步峰值减少 9.23 GB 的主要来源。这个估算反映的是同时存活的张量大小。HBM 实际流量取决于读写次数和硬件行为。

进入双表更新窗口时，两张 BF16 梯度合计约 3.072 GB，本层 W/M 暂存约 3.840 GB，两部分已经占约 6.913 GB。再加上主干、行统计和临时缓冲，PTB 融合路径的整步峰值为 7.16 GB。单张表只计本表 W/G/M 约为 5.377 GB，两个口径对应不同的内存生命周期。[双表实测](SINKHORN_PTB_VALIDATION.md#四卡实测结果)

## 第一步融合动量更新与筛行准备

每个元素按以下顺序用 FP32 计算。先更新记入下一步的动量，再构造供本步归一化的方向。这里 A 是本步的临时量。

~~~text
scaled_g = (1 - beta) * FP32(G)
M_new    = beta * M_old + scaled_g
A        = beta * M_new + scaled_g
~~~

`get_momentum_norm_kernel` 给每个向量核分配 16 行一个 tile，用双缓冲交错搬运与向量计算。每行 256 维分四段，每段 64 个元素。核内读取 G 和旧 M，沿用官方 `vmadd` 更新 M 的顺序，再用 `vaxpy` 生成 A。每段累加 A 的平方，按 `(0 + 2) + (1 + 3)` 的树顺序合并四段，做行内求和与开方。A 留在该核的向量计算过程中，核只把新 M 和每行一个范数 `length[i]` 写回 HBM。保留这个算术顺序也保留了各条指令的舍入点，便于对照阈值附近和 FP8 舍入附近的输入。[动量与行范数核](validation/sinkhorn_tilelang_recompute.py#L208)

调用方在每卡对行范数求和，对这个 FP32 标量执行一次 AllReduce。阈值为 `tau × 全局范数和 / 全局行数`。和官方对照一样，用严格大于生成 `keep`，令 `row_scale[i]` 初始为 1 或 0。筛选依据是含历史动量的 A，所以当前 G 为零的行仍可能参与更新。PTB 调用按四卡等长物理分片计算分母。独立 HBM 接口可传真实 `global_rows` 并接收去 padding 的局部视图。[阈值、掩码与独立接口](validation/sinkhorn_tilelang_update.py#L54)

## 中间五轮如何用重计算换掉大矩阵

这一轮更新中，G 的内容与刚存下的 `M_new` 已经确定。每圈重新算 `A = (1 - beta) × FP32(G) + beta × M_new` 就能得到这一行的初始方向。归一化历史分别用两个数组存储，行缩放 `r[i]` 和列缩放 `c[j]`。两者合起来表示对 A 已经执行的归一化。

~~~text
对每行 i
    x[j] = r[i] * A[i,j] * c[j]                 # 256 个值留在该核片上
    inv  = 1 / (sqrt(sum_j(x[j]^2)) + eps)
    r[i] = r[i] * inv
    对同一个向量核负责的所有行，按列累加 (x[j] * inv)^2

把同一卡所有向量核的 256 维列平方和相加，得到 local_sums[256]
global_sums = AllReduceSUM(local_sums)
c[j] = c[j] / (sqrt(global_sums[j]) + eps)
~~~

一行归一化时，核把每个维度的平方直接加到片上的列累加器。该核处理完分到的所有行，才向 HBM 写一行 256 维累加结果。随后复用官方 `engram_sinkhorn_step_reduce` 把同卡各核的结果合成一个 256 维 FP32 向量，每卡提交的输入是 **1 KiB**。全局和返回后，每卡用同样的方式更新列缩放。下一轮行范数取决于这个全局列缩放，因此每一轮都要等自己的归约结束。[行归一化和分核列平方和](validation/sinkhorn_tilelang_recompute.py#L33) · [本卡归约与 HCCL](validation/sinkhorn_tilelang_update.py#L68)

向量核以 256 行为批次调度并设置四级缓冲，在 Unified Buffer 里用 `matrix_ub[256]` 暂存当前行。第一遍重建该行的方向、施加行列缩放并求行范数，第二遍读片上的这一行，乘倒数并直接累加列平方。更新后的行缩放回写 HBM。当前核还写出每行一个 `row_norm`，后续阶段只读取累计的行缩放。每张表先做一次阈值标量归约，再做五次列向量归约。最后一次行归一化在写回核内完成，对应配置的 K=11。[核内 UB 和回写](validation/sinkhorn_tilelang_recompute.py#L57)

## 最后一轮如何直接写回 FP8

`get_writeback_kernel` 同样按 16 行分 tile、双缓冲。读 G、已更新的 M、旧 FP8 W，以及累计的行列缩放。每行在核内重建 A 后，按官方 256 维 finalizer 的归约树求行范数。把每个坐标乘以 `sqrt(256) / (norm + eps)` 得到最终方向 D。随后在同一核内把旧 W 从 E4M3FN 解包为 FP32，用 `vaxpy` 执行 `W - (lr × gamma) × D`，限幅到 `[-448, 448]`，转换为 FP8，直接写回原来的 W。D 与转换后的 FP32 权重计算都留在这个核里。[原地 FP8 写回核](validation/sinkhorn_tilelang_recompute.py#L138) · [写回调用和步长](validation/sinkhorn_tilelang_update.py#L103)

`update_chunked` 的 `chunk_rows` 参数服务较早的分块方案。双融合的三个向量核各接收整块本卡分片，由上述 16 行和 256 行 tile 在设备内部调度。PTB 的 W/M 主机搬运也按整片进行，两张表串行走完上卡、计算、回写和副本刷新。[模式选择与内核入口](validation/sinkhorn_tilelang_update.py#L32)

## 精度和边界

- 当前独立入口要求同卡、连续的 `[local_valid_rows, 256]` 张量，W 为无块比例 E4M3FN，G 为 BF16，M 为 FP32。中间向量运算用 FP32。官方 SIMD 算术顺序、归约树与 FP8 限幅都影响最后写回的字节。主机查表的 BF16 副本由已经量化的 W 转换得到。[输入约束](validation/sinkhorn_tilelang_update.py#L119)
- 全局某列的平方和为零时，融合路径将其列缩放置零，防止连续除以极小的 `eps` 后溢出。空分片提交零列平方和，仍参与集体通信。边界对拍的基线也开启零列保护，覆盖零列、空分片、尾块、阈值与 FP8 舍入。[边界对照脚本](validation/check_sinkhorn_writeback.py) · [边界原始结果](validation/sinkhorn_writeback_edge_results.json)
- 四卡稠密更新对比了最终 FP8 W、FP32 M 与保留行掩码。256 步 PTB 主机卸载训练对比了逐步 loss、预测及末步全量状态摘要。验证范围是这里的精度组合和测试分片。[稠密更新对照](validation/sinkhorn_dense_writeback_results.json) · [PTB 对照](SINKHORN_PTB_VALIDATION.md)

## 设备 profiling

此前已采集两层主干、单张满尺寸表的四卡卸载 trace。该实验中每卡每方向搬运 3.840 GB。设备事件按每步每阶段的最慢 rank 取 P50。[完整阶段结果](SINKHORN_OFFLOAD_VALUE.md#四卡卸载训练和-profiling-结果) · [基线设备时间线](validation/sinkhorn_offload_trace_baseline.csv) · [融合版设备时间线](validation/sinkhorn_offload_trace_fused_prepare_writeback.csv)

| 单张表的阶段 | 官方核组合 | 双融合 |
| --- | ---: | ---: |
| 读入 W/M | 76.27 ms | 76.28 ms |
| 动量和阈值 | 6.16 ms | 2.86 ms |
| 五轮归一化与通信 | 32.03 ms | 33.55 ms |
| 最终归一化与 FP8 写回 | 13.67 ms | 2.75 ms |
| W/M 返回主机 | 76.23 ms | 76.22 ms |

方向重算本身略慢。每次扫描行时要读每元素共 6 字节的 G 和 M，原路径读每元素 4 字节的 A，而且要多做一次方向合成。实测节省集中在前后两端，写回阶段贡献最大。大块主机搬运保持同样体量，两方向约 152.5 ms，占融合后单表窗口约 80%。

### 四卡双表 PTB 实测

在四张 Ascend 950DT 上用相同的六层 PTB 配置独立复跑。每卡每表 3,000,320 行 × 256 维，W/M 每个方向各 3.8404 GB。各路径先跑 12 步，随后在第 13–17 步按层采分段事件，每个样本按阶段取四卡最大值，再取五步 P50。H2D 到 D2H 用 NPU 事件，BF16 查表副本刷新用 CPU 计时，从阻塞的掩码回传完成后起算。各阶段最大值可能来自不同 rank。[四卡逐样本事件数据](validation/sinkhorn_ptb_profile_results.json)

| 单表阶段的 P50，ms | 第 1 层官方 | 第 1 层融合 | 第 4 层官方 | 第 4 层融合 |
| --- | ---: | ---: | ---: | ---: |
| W/M 上卡 | 76.29 | 76.42 | 76.29 | 76.29 |
| 动量与筛行阈值 | 6.16 | 2.95 | 8.58 | 5.65 |
| 五轮归一化与通信 | 32.41 | 33.54 | 32.42 | 33.54 |
| 最终归一化与 FP8 写回 | 13.67 | 2.76 | 13.68 | 2.76 |
| W/M 回主机 | 76.22 | 76.23 | 76.22 | 76.23 |
| CPU 刷新 BF16 查表副本 | 12.50 | 12.62 | 12.39 | 12.76 |

两张表的写回阶段各省约 **10.9 ms**，五轮归一化各增加约 **1.12 ms**。动量与筛行阶段每表再省约 3 ms。第 4 层准备区间还包含各 rank 到达阈值 AllReduce 的等待，拆到单核时应查看时间线中各自的动量核。双向 W/M 搬运每表仍约 152.5 ms。

另取第 18 步用 Ascend Profiler 采集 rank 0 的完整训练步。每张表的更新窗口从首个大块 DMA 开始，到最后一个大块 DMA 结束。两组每表都出现 30 个超过 1 ms 的 DMA 任务和 6 次 HCCL AllReduce，归约载荷为 1 个 FP32 标量加 5 个各含 256 个 FP32 的向量。两个表的设备窗口分别由 **204.64 → 191.71 ms** 和 **206.86 → 194.57 ms**。基线第 1 层写回可见约 6.66 ms 的 finalize，后接权重转换、AXPY、clamp 和 FP8 转换。融合版对应一个约 2.76 ms 的 writeback 核。[官方设备时间线](validation/sinkhorn_ptb_trace_baseline.csv) · [融合设备时间线](validation/sinkhorn_ptb_trace_fused_prepare_writeback.csv)

这次时间线捕获用于归因。先前 256 步的整步吞吐和显存峰值来自关闭 profiler 的训练运行，包含完整主干、两张表的更新和搬运。约 9.23 GB 的显存差来自分配器峰值，这次设备时间线记录了核与 DMA 的执行时间。[256 步训练与计时口径](SINKHORN_PTB_VALIDATION.md#计时与数值口径)

在这个四卡训练入口中，官方核的执行时间可以从同一条 rank 0 时间线单独读出。第 1 层的 momentum、五次 step 合计、五次 step_reduce 合计、finalize 分别为 3.141、32.014、0.008、6.662 ms。第 4 层分别为 3.098、32.005、0.009、6.631 ms。这些数值只累计对应设备核的任务时长。筛行、HCCL、FP8 写回和主机搬运均由训练脚本调度，分别出现在 trace 的其他任务里。[四卡基线设备任务](validation/sinkhorn_ptb_trace_baseline.csv)

### DeepSeek 官方仓库原样运行

2026-12-15 在单张 Ascend 950DT 上直接运行 TileKernels 提交 `370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18` 自带的数值对照用例。运行前逐字节核对了本地源码与该提交的官方归档。先执行选定用例，再用 CANN 9.2.1 的 `msprof` 包住同一条 pytest 命令采集设备时间线，两次均为 **5 passed**。[官方测试入口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tests/engram/test_engram_sinkhorn.py)

| 官方用例 | 输入 | 设备核单次执行 |
| --- | --- | ---: |
| momentum update | 2,560,256 元素，BF16 梯度、FP32 动量、Nesterov | 12.440 µs |
| step | 100,001 行 × 256 维 | 248.594 µs |
| step_reduce | 26 × 256 局部列统计 | 2.205 µs |
| step_reduce | 64 × 256 局部列统计 | 2.469 µs |
| finalize | 100,001 行 × 256 维 | 233.793 µs |

这五条任务均为 AI Vector Core 执行。表中取的是设备任务时长，每个用例独立校验一个核。跨卡归约、主机搬运及 FP8 权重写回的时间取自上一节的四卡训练。仓内 CSV 保留了官方用例的核名、设备和流编号、相对开始时间、耗时。服务器的完整采集保留在该次运行的 `mindstudio_profiler_output`，含 `msprof_*.json` 和 `op_summary_*.csv`。[官方用例设备任务摘录](validation/sinkhorn_tilekernels_upstream_trace.csv)

在上述 TileKernels 提交和能运行其昇腾后端的环境中，从 TileKernels 仓库根目录复现该采集。

```bash
TK_TEST_LEVEL=1 msprof --output="$TRACE_DIR" --task-time=on --ai-core=off \
  python -m pytest -p no:cacheprovider -q \
  'tests/engram/test_engram_sinkhorn.py::test_engram_sinkhorn_momentum_update[numel=2560256,grad_dtype=bf16,momentum_dtype=fp32,nesterov=True,beta1=0.95,]' \
  'tests/engram/test_engram_sinkhorn.py::test_engram_sinkhorn_step[num_rows=100001,head_dim=256,eps=1e-20,]' \
  'tests/engram/test_engram_sinkhorn.py::test_engram_sinkhorn_step_reduce' \
  'tests/engram/test_engram_sinkhorn.py::test_engram_sinkhorn_finalize[num_rows=100001,head_dim=256,eps=1e-20,]' \
  -k 'not 5120'
```

### 双表 PTB profiling 的复现方式

在 PTB 环境中，先设置数据目录、模型目录、结果 JSON 和 trace 目录。脚本以相同顺序回放最后 5 个 batch 来采事件，再单独采一条时间线。[PTB 环境和输入](SINKHORN_PTB_VALIDATION.md#复现)

```bash
npu-run submit 4 --minutes 20 -- torchrun --standalone --nproc-per-node=4 \
  validation/validate_sinkhorn_ptb.py --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" \
  --steps 12 --valid-batches 1 --output "$PROFILE_JSON" --trace-dir "$TRACE_DIR"
```
