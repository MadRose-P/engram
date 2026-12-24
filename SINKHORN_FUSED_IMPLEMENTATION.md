# 昇腾 Engram SinkhornMomentum 双融合实现

[四种方案](README.md#四种方案)中的双融合·不卸载和双融合·卸载使用同一套设备核（`fused_prepare_writeback`）。它把**动量更新与初始行范数**合并到一个核，把**最终行归一化与 FP8 权重写回**合并到另一个核。中间五轮用 BF16 梯度和已更新的 FP32 动量重建当前行的 Nesterov 方向。贯穿整次更新的大状态仍是权重 W、梯度 G、动量 M。每轮另外保留行缩放、列缩放及归约统计。整个分片的 FP32 方向矩阵无需分配。[调度代码](validation/sinkhorn_tilelang_update.py#L32) · [三个昇腾向量核](validation/sinkhorn_tilelang_recompute.py)

## 先对照不卸载的两组

**两组都把 W 和 M 留在卡上。** “核”是 NPU 上一次执行的一段计算；“融合”是把先后依赖的动作放进一次计算，让中间结果留在片上。下表 A、B 是实验代号；公式中的 A 则是候选方向矩阵。看不懂 W/M/G 时先读[第 7 行的例子](SINKHORN_WALKTHROUGH.md)。

| 操作 | A 官方核·不卸载 | B 双融合·不卸载 |
|---|---|---|
| 前向怎么读一行 | NPU 取 FP8 行转 BF16 | NPU 取 FP8 行转 BF16 |
| 持有者怎么合并梯度 | NPU 按行累加 FP32 | NPU 按行累加 FP32 |
| 生成候选方向 | 用 G 和旧 M 更新一次 M，再用 G 和新 M 算方向 | 用 G 和旧 M 更新一次 M，再用 G 和新 M 算方向 |
| 准备阶段留下什么 | 新 M、整片 FP32 初始方向，另读方向算行长度 | 新 M、每行一个 FP32 长度 |
| 筛行标准 | 行长度严格大于全表平均行长度的 0.001 倍 | 行长度严格大于全表平均行长度的 0.001 倍 |
| 五轮如何取得初始方向 | 每轮从显存读取存好的方向 | 每轮从 G 和同一份新 M 片上重建 |
| 每表跨卡求和 | 1 次标量＋5 次列向量 | 1 次标量＋5 次列向量 |
| 写回临时矩阵 | 整片 FP32 最终方向、整片 FP32 旧权重 | 片上按块算完，直接写 W |
| 最终权重 | FP32 减法、限幅、单位尺度 FP8 | FP32 减法、限幅、单位尺度 FP8 |

[四卡独立单表](SINKHORN_RFC_HANDOFF.md#单表扩卡与峰值)：更新 P50 从 52.38 降到 39.41 ms，张量峰值从 14.651 降到 5.421 GB。[四卡六层双表](SINKHORN_RFC_HANDOFF.md#双表整步)：两表更新 P50 从 104.45 降到 78.39 ms，整步 P50 从 833.35 降到 801.80 ms。以下再看相同两套核如何接到主机卸载上。

## 从训练步到更新核

以四卡 PTB 双表实验的双融合·卸载（串行卸载）为例。每张表按行分片，当前 rank 的分片为 3,000,320 行 × 256 维。两张表的 W 和 M 在锁页 DDR 中跨步保存，两张表的稠密 BF16 G 在 NPU 上。前向由 FSDPTurbo 按行号路由并从 CPU 查 BF16 权重，反向按 owner 汇总稀疏梯度，再由测试驱动散写进 G。优化器逐层处理，先把本层 W/M 暂存到 NPU，更新结束后传回主机，最后按有效行掩码刷新 BF16 查表副本。阻塞的掩码回传在相同流上排在 W/M 回写之后，CPU 读取的是新权重。主干用独立的 AdamW。[PTB 的状态和梯度入口](validation/validate_sinkhorn_ptb.py#L100) · [W/M 搬运和核调度](validation/benchmark_sinkhorn_offload_training.py#L30) · [整步计时边界](validation/compare_sinkhorn_tilelang_training.py#L124)

~~~mermaid
flowchart TD
    DDR["CPU 锁页 DDR 中的 FP8 W 和 FP32 M"] -->|"每表每卡，整片上卡"| HBM["本卡 HBM，暂存 W/M 整片"]
    G["本卡 HBM 中的 BF16 梯度 G 整片"] -->|"HBM → UB，每核每块最多 16 行"| P["在片上更新 M，顺手算行范数"]
    HBM -->|"准备核只取 M，每块最多 16 行"| P
    P -->|"每块写回新 M 和行范数"| S["本卡 HBM 中的新 M 和每行一个范数"]
    S --> T["标量 AllReduce，生成保留行掩码"]
    T --> N["每轮重建方向并做行归一化"]
    N --> R["按核、按卡加总列平方和"]
    R --> C["更新 256 维列缩放"]
    C -->|"重复至五轮结束"| N
    C -->|"第 11 次归一化"| F["重建方向，更新并压回 FP8 W"]
    HBM -->|"最终写回核才读 W"| F
    F -->|"本表整片更新结束，W/M 从 HBM 回 DDR"| BF["按掩码刷新 BF16 查表副本"]
~~~

以单表单卡 300 万行 × 256 维为例，H2D 一次暂存本分片的 W（0.768 GB）和 M（3.072 GB），G（1.536 GB）已经在 HBM，合计 5.376 GB。准备核的一个满块是 16 行 × 256 维，从 HBM 向 UB 读入 8 KiB 的 BF16 G 和 16 KiB 的 FP32 M，在片上更新后向 HBM 写回 16 KiB 的新 M 和 64 字节的行范数。各向量核并行处理自己的块，准备核为这些缓冲设置了双缓冲。直到本分片完成最终 FP8 写回，才向 DDR 提交整片新 W 和 M。主机与设备间每个方向的逻辑载荷各为 3.840 GB，底层 DMA 可以拆成多个任务。[主机分片的分配](validation/validate_sinkhorn_ptb.py#L100) · [整片传输](validation/benchmark_sinkhorn_offload_training.py#L46) · [16 行块的读写](validation/sinkhorn_tilelang_recompute.py#L237)

## 两套核分别向显存写入什么

下表沿用 PTB 的两种卸载方案，只看 W/G/M 已上卡后的计算。不卸载时设备核相同。官方核·卸载调用 DeepSeek TileKernels 的官方昇腾 momentum、step、step_reduce、finalize 四个核。本项目的 Python 调用方负责全局筛选、HCCL 归约和权重写回。下面用约 300 万行计算逻辑大小，GB 取十进制。[官方核的对照调用](validation/benchmark_sinkhorn_tilelang.py#L31) · [TileKernels 固定版本](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18)

| 阶段 | 官方核·卸载写入 HBM 的内容 | 双融合·卸载写入 HBM 的内容 |
| --- | --- | --- |
| 动量准备与筛行 | 原地更新 M，生成约 3.072 GB 的 FP32 初始方向 A。框架读 A 算行范数，再按掩码把被过滤的行清零 | 原地更新 M，每行只写一个 FP32 范数，约 12 MB。用行缩放承载掩码 |
| 五轮行列归一化 | 每轮读 A，更新行缩放，写各向量核的列平方和 | 每轮读 G 和 M，在片上重建 A，更新行缩放，写各向量核的列平方和 |
| 最终归一化与更新 | finalize 核写约 3.072 GB 的 FP32 最终方向。框架把 W 转成约 3.072 GB 的 FP32 张量，再更新、限幅并写回 FP8 | 片上完成最后一次行归一化、权重更新、限幅和 FP8 转换，直接覆写 W |

官方核·卸载中，初始 A 还活着时，最后一段会同时持有 FP32 最终方向和 FP32 权重工作张量。三个矩阵各约 3.072 GB，合计约 9.216 GB，解释了 PTB 整步峰值减少 9.23 GB 的主要来源。这个估算反映的是同时存活的张量大小。HBM 实际流量取决于读写次数和硬件行为。

### 一张表更新与双表训练的单卡 HBM 峰值

单表实验只更新一张 300 万行的本卡分片。W/G/M 占 5.376 GB，独立更新峰值（含临时张量）为官方核·不卸载 14.650 GB、双融合·不卸载 **5.420 GB**。另一次单层 Engram 卸载训练把 W/M 的真实双向搬运也算进去，双融合·卸载的整步张量峰值为 **5.423 GB**。[独立算子结果](validation/sinkhorn_dense_writeback_results.json) · [单表主机卸载训练](SINKHORN_OFFLOAD_VALUE.md)

双融合·卸载的双表实验使用六层文本主干，层索引 1 和 4 各有一张 Engram 表（层号从 0 开始）。初始化时，训练脚本为每张表各分配一个 NPU 稠密梯度缓冲区。反向结束后先把两份稀疏梯度分别填入自己的缓冲区，再依次更新两层。更新第一张表期间，第二张的 G 已经在 HBM。轮到第二张时，第一张的 G 仍保留供下步复用。这是训练脚本选择的梯度生命周期。每张 W/M 只在更新自己的表时上卡。[梯度分配和填充](validation/validate_sinkhorn_ptb.py#L100) · [更新顺序](validation/compare_sinkhorn_tilelang_training.py#L124)

每卡每表补齐到 3,000,320 行后，两份 G 共 3.072 GB，当前层的 W/M 共 3.840 GB，按未舍入的字节数合计 **6.913 GB**，已经超过 6 GB。四卡 256 步补测在每层更新前重置张量分配峰值，在完成 W/M 回传、掩码同步和主机 BF16 副本刷新后读取。256 步内，层 1 的单卡张量峰值为 **7.152 GB**，层 4 为 **7.156 GB**，两张表串行更新窗口的峰值取二者较大值。最高点在第 146 步更新层 4 时，当时仍存活的主干张量也计入这个数。框架分配器在更新窗口内的保留峰值为 **7.451 GB**，包含供复用的缓存块。此次补测与此前 256 步的逐步 loss、测试集结果和末步全量状态摘要一致。[各步、各层的窗口峰值](validation/sinkhorn_ptb_update_peak.json)

## 第一步融合动量更新与筛行准备

先看一张卡上的一张表。约 300 万行按**行**切块，每行的 256 个维度都交给同一个向量核。本层 W/M 从主机上卡后，准备核每次从本卡 HBM 取最多 16 行到片上，算完再取下一块。官方核也按块执行。两套实现的区别在于，哪些结果需要写回 HBM 留给下一个核。

沿着官方的 Nesterov 公式看，第 $i$ 行的梯度是 $G_i$，上一步留下的动量是 $M_{t-1,i}$。先更新本步动量，再用新动量构造初始方向。下式按元素用 FP32 计算。

$$
M_{t,i}=\beta M_{t-1,i}+(1-\beta)G_i,\qquad
A_i=\beta M_{t,i}+(1-\beta)G_i .
$$

官方动量核把 $M_t$ 和整张 $A$ 都写回 HBM，后面的核可以直接读 $A_i$。融合准备核算出同一行 $A_i$，当场求出行范数，再写回 $M_{t,i}$ 和一个范数。处理完 300 万行，筛行只需读约 12 MB 的范数。假如保存整张 $A$，需要 $3{,}000{,}000\times256\times4=3.072$ GB。

`get_momentum_norm_kernel` 给每个向量核分配 16 行一个 tile，用双缓冲交错搬运与向量计算。每行 256 维分四段，每段 64 个元素。核内读取 G 和旧 M，沿用官方 `vmadd` 更新 M 的顺序，再用 `vaxpy` 生成 A。每段累加 A 的平方，按 `(0 + 2) + (1 + 3)` 的树顺序合并四段，做行内求和与开方。A 留在该核的向量计算过程中，核只把新 M 和每行一个范数 `length[i]` 写回 HBM。保留这个算术顺序也保留了各条指令的舍入点，便于对照阈值附近和 FP8 舍入附近的输入。[动量与行范数核](validation/sinkhorn_tilelang_recompute.py#L217)

调用方在每卡对行范数求和，对这个 FP32 标量执行一次 AllReduce。阈值为 `tau × 全局范数和 / 全局行数`。两套核都用严格大于生成 `keep`，令 `row_scale[i]` 初始为 1 或 0。筛选依据是含历史动量的 A，所以当前 G 为零的行仍可能参与更新。PTB 调用按四卡等长物理分片计算分母。独立 HBM 接口可传真实 `global_rows` 并接收去 padding 的局部视图。[阈值、掩码与独立接口](validation/sinkhorn_tilelang_update.py#L66)

## 中间五轮如何用重计算换掉大矩阵

本训练步余下的计算一直读取同一份 $G$ 和 $M_t$。每次轮到第 $i$ 行，就用上面的第二条公式重建同一个 $A_i$。之前各轮的行缩放累乘在 $r_i$ 里，列缩放累乘在 $c_j$ 里。于是第 $i$ 行第 $j$ 个维度当前的值随时能在片上还原为

$$
x_{ij}=r_i\,A_{ij}\,c_j .
$$

初始 $r_i$ 取筛行掩码的 0 或 1，所有 $c_j$ 从 1 开始。一轮先用整行的 256 个值算行范数，再用归一化后的值累加每列的平方和。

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

一行归一化时，核把每个维度的平方直接加到片上的列累加器。该核处理完分到的所有行，才向 HBM 写一行 256 维累加结果。随后复用官方 `engram_sinkhorn_step_reduce` 把同卡各核的结果合成一个 256 维 FP32 向量，每卡提交的输入是 **1 KiB**。全局和返回后，每卡用同样的方式更新列缩放。下一轮行范数取决于这个全局列缩放，因此每一轮都要等自己的归约结束。[行归一化和分核列平方和](validation/sinkhorn_tilelang_recompute.py#L33) · [本卡归约与 HCCL](validation/sinkhorn_tilelang_update.py#L86)

向量核以 256 行为批次调度并设置四级缓冲，在 Unified Buffer 里用 `matrix_ub[256]` 暂存当前行。第一遍重建该行的方向、施加行列缩放并求行范数，第二遍读片上的这一行，乘倒数并直接累加列平方。更新后的行缩放回写 HBM。当前核还写出每行一个 `row_norm`，后续阶段只读取累计的行缩放。每张表先做一次阈值标量归约，再做五次列向量归约。最后一次行归一化在写回核内完成，对应配置的 K=11。[核内 UB 和回写](validation/sinkhorn_tilelang_recompute.py#L57)

### 两张卡，三行数据，手算到下一轮

把 256 维缩成 2 维，设三行都通过筛选，手算时略去 $\epsilon$。卡 0 负责前两行，卡 1 负责第三行。第一轮的 $r_i$ 和 $c_j$ 都是 1，因此当前行就是从 $G_i$ 和 $M_{t,i}$ 重建的 $A_i$。

| 所在卡 | 重建的 $A_i$ | 行范数 | 行归一化后的值 | 加进本卡列累加器的数 |
| --- | --- | ---: | --- | --- |
| 卡 0 | $(3,4)$ | 5 | $(3/5,4/5)$ | $(9/25,16/25)$ |
| 卡 0 | $(4,3)$ | 5 | $(4/5,3/5)$ | $(16/25,9/25)$ |
| 卡 1 | $(0,5)$ | 5 | $(0,1)$ | $(0,1)$ |

卡 0 把自己两行按列加起来，提交 $(1,1)$。卡 1 提交 $(0,1)$。AllReduce 求和后，两卡都拿到 $(1,2)$。接下来每张卡自己算列缩放，第一列乘 $1/\sqrt{1}=1$，第二列乘 $1/\sqrt{2}$。到这里三行各自的 $r_i=1/5$，两卡都有 $c=(1,1/\sqrt{2})$。在实际 256 维的表上，每卡每轮提交的就是一行 256 个 FP32，共 1 KiB。

下一轮再看卡 0 的第一行。核读这行的 $G$ 和 $M_t$，重新得到 $(3,4)$，乘上保存的行缩放和列缩放，得到 $(3/5,\;4/(5\sqrt{2}))$。这就是下一次行归一化的输入。这个例子也说明了为什么按块扫描可以节省显存，以及为什么一个块不能独自跑完五轮。第一行在第二轮要用的 $1/\sqrt{2}$ 包含了卡 1 上第三行的贡献。

## 最后一轮如何直接写回 FP8

五轮行、列归一化共十次。第十一次只做行归一化。取一块最多 16 行，对每行再次重建 $A_i$ 和当前的 $x_i$，然后按公式生成最终方向并更新权重。

$$
D_i=\frac{\sqrt{256}}{\lVert x_i\rVert_2+\epsilon}\,x_i,\qquad
W_i\leftarrow\operatorname{FP8}\!\left(\operatorname{clip}(W_i-\mathrm{lr}\,\gamma D_i,-448,448)\right).
$$

数一行数据在一个训练步里的经历，$M_t$ **只更新一次**。初始方向 $A_i$ **共计算七次**，准备阶段一次、五轮各一次、最终写回一次。每次算出的方向只活到当前核用完这行。最后一次连 $D_i$ 和用于更新的 FP32 权重也留在片上，写回 HBM 的是更新后的 FP8 权重。

`get_writeback_kernel` 同样按 16 行分 tile、双缓冲。读 G、已更新的 M、旧 FP8 W，以及累计的行列缩放。每行在核内重建 A 后，按官方 256 维 finalizer 的归约树求行范数。把每个坐标乘以 `sqrt(256) / (norm + eps)` 得到最终方向 D。随后在同一核内把旧 W 从 E4M3FN 解包为 FP32，用 `vaxpy` 执行 `W - (lr × gamma) × D`，限幅到 `[-448, 448]`，转换为 FP8，直接写回原来的 W。D 与转换后的 FP32 权重计算都留在这个核里。[原地 FP8 写回核](validation/sinkhorn_tilelang_recompute.py#L138) · [写回调用和步长](validation/sinkhorn_tilelang_update.py#L131)

`update_chunked` 的 `chunk_rows` 参数服务较早的分块方案。双融合的三个向量核各接收整块本卡分片，由上述 16 行和 256 行 tile 在设备内部调度。PTB 的 W/M 主机搬运也按整片进行，两张表串行走完上卡、计算、回写和副本刷新。[模式选择与内核入口](validation/sinkhorn_tilelang_update.py#L32)

## 精度和边界

- 当前独立入口要求同卡、连续的 `[local_valid_rows, 256]` 张量，W 为无块比例 E4M3FN，G 为 BF16，M 为 FP32。中间向量运算用 FP32。官方 SIMD 算术顺序、归约树与 FP8 限幅都影响最后写回的字节。主机查表的 BF16 副本由已经量化的 W 转换得到。[输入约束](validation/sinkhorn_tilelang_update.py#L144)
- 全局某列的平方和为零时，仅融合写回和双融合·不卸载都将其列缩放置零，防止连续除以极小的 `eps` 后溢出。空分片提交零列平方和，仍参与集体通信。边界对照中的官方核·不卸载也开启零列保护，覆盖零列、空分片、尾块、阈值与 FP8 舍入。[边界对照脚本](validation/check_sinkhorn_writeback.py) · [边界原始结果](validation/sinkhorn_writeback_edge_results.json)
- 四卡稠密更新对比了最终 FP8 W、FP32 M 与保留行掩码。256 步 PTB 主机卸载训练对比了逐步 loss、预测及末步全量状态摘要。验证范围是这里的精度组合和测试分片。[稠密更新对照](validation/sinkhorn_dense_writeback_results.json) · [PTB 对照](SINKHORN_PTB_VALIDATION.md)

## 设备 profiling

### 在 MindStudio 查看 PIPE

2026-12-16 用四卡双表 PTB 的同一配置重跑官方核·卸载和双融合·卸载，在第 18 步对 rank 0 启用 `Level1` 和 `PipeUtilization`。每卡每表 3,000,320 行 × 256 维。时间线可定位查表、主干计算、H2D、更新、HCCL 和 D2H。在 MindStudio Insight 导入对应的 `ascend_pytorch_profiler_0.db`，搜索 `Engram/layer_1` 或 `Engram/layer_4` 定位单表窗口，按下表核名查看 AIV 的 Vector、Scalar、MTE2、MTE3 指标。同目录的 `kernel_details.csv` 也有这些计数。旧采集目录 `engram-quality/ptb-profile-dec15` 使用 Level0，只记录任务时间线。

| 第 1 层设备核 | 调用耗时 | Vector | MTE2 | MTE3 |
| --- | ---: | ---: | ---: | ---: |
| 官方核·卸载：`engram_sinkhorn_step_kernel_asc_kernel` | 6.396 ms | 79.0% | 99.9% | 0.8% |
| 双融合·卸载：`recompute_step_kernel_kernel` | 6.693 ms | 82.7% | 99.9% | 0.8% |
| 官方核·卸载：`engram_sinkhorn_finalize_kernel_asc_kernel` | 6.647 ms | 65.6% | 99.9% | 81.2% |
| 双融合·卸载：`writeback_kernel` | 2.749 ms | 97.9% | 82.9% | 33.8% |

中间两种 step 各取同一训练步内五次调用的中位数。最后两行各取一次调用，官方 finalize 只生成 FP32 方向，随后还有单独的权重转换和写回任务。融合 writeback 一次完成了整段更新。各 PIPE 可重叠，表中百分比为各自的活跃时间占比。MTE2、MTE3 对应这些向量核从 HBM 读入和写回 HBM 的搬运流水，传输字节数需用另一个指标衡量。[两层全部 48 次 Sinkhorn 核调用的 PIPE 计数](validation/sinkhorn_ptb_pipe.csv)

下面两个 ZIP 都是本项目实测输出的 profiling 数据。下载到本机并解压，用已有的 MindStudio Insight 导入对应文件。服务器上也有同一份采集，位于实验账号主目录下的 `engram-pipe-dec16/`。[四卡整步及官方用例采集包](validation/profiling/mindstudio-training.zip) · [单核 PIPE 流水采集包](validation/profiling/mindstudio-pipe-kernels.zip)

| 要看的内容 | 压缩包及其中的入口 | 在哪里看 |
| --- | --- | --- |
| 四卡训练整步，比较同样大小的表 | `mindstudio-training.zip` 内的 `ptb/baseline/` 和 `ptb/fused_prepare_writeback/`，各有一个 `ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_0.db` | 在 MindStudio Insight 时间线上对齐同层的 `Engram/SinkhornMomentum`，查看设备核和前后的整片搬运 |
| 官方仓库原样执行的数值用例 | 同一压缩包内的 `official-source/PROF_*/msprof_*.db` | 按 `engram_sinkhorn` 搜索。五个官方用例设备任务均含 AIV PIPE 计数 |
| 单个核内部的流水交叠 | `mindstudio-pipe-kernels.zip` 内按设备核名分目录，各有 `visualize_data.bin` 和 `trace.json` | 在 MindStudio Insight 导入对应核的 BIN，展开向量核的 SCALAR、VECTOR、MTE2、MTE3 泳道 |

单核流水用 `msprof op --aic-metrics=PipeTimeline` 在单卡另采。准备、行归一化和写回使用 32,768 行 × 256 维，以便逐块查看，局部列归约使用每核一行的统计量。采集器提示部分核超过 108 个 sub-block，动态插桩可能漏记部分子块。官方动量核另有通道报告丢数，核内时间线可用于查看已采到的重叠片段。包内各核的 `run.log` 保留了采集器提示。观察 300 万行分片的耗时、主机搬运及跨卡等待时，使用上表的四卡训练数据库。

### 单表卸载实验

此前已采集两层主干、单张满尺寸表的四卡卸载 trace。该实验中每卡每方向搬运 3.840 GB。设备事件按每步每阶段的最慢 rank 取 P50。[完整阶段结果](SINKHORN_OFFLOAD_VALUE.md#四卡卸载训练和-profiling-结果) · [官方核·卸载设备时间线](validation/sinkhorn_offload_trace_baseline.csv) · [双融合·卸载设备时间线](validation/sinkhorn_offload_trace_fused_prepare_writeback.csv)

| 单张表的阶段 | 官方核·卸载 | 双融合·卸载 |
| --- | ---: | ---: |
| 读入 W/M | 76.27 ms | 76.28 ms |
| 动量和阈值 | 6.16 ms | 2.86 ms |
| 五轮归一化与通信 | 32.03 ms | 33.55 ms |
| 最终归一化与 FP8 写回 | 13.67 ms | 2.75 ms |
| W/M 返回主机 | 76.23 ms | 76.22 ms |

方向重算本身略慢。每次扫描行时要读每元素共 6 字节的 G 和 M，原路径读每元素 4 字节的 A，而且要多做一次方向合成。实测节省集中在前后两端，写回阶段贡献最大。大块主机搬运保持同样体量，两方向约 152.5 ms，占双融合·卸载单表窗口约 80%。

### 四卡双表 PTB 实测

在四张 Ascend 950DT 上用相同的六层 PTB 配置独立复跑。每卡每表 3,000,320 行 × 256 维，W/M 每个方向各 3.8404 GB。各路径先跑 12 步，随后在第 13–17 步按层采分段事件，每个样本按阶段取四卡最大值，再取五步 P50。H2D 到 D2H 用 NPU 事件，BF16 查表副本刷新用 CPU 计时，从阻塞的掩码回传完成后起算。各阶段最大值可能来自不同 rank。[四卡逐样本事件数据](validation/sinkhorn_ptb_profile_results.json)

| 单表阶段的 P50，ms | 层 1 官方核·卸载 | 层 1 双融合·卸载 | 层 4 官方核·卸载 | 层 4 双融合·卸载 |
| --- | ---: | ---: | ---: | ---: |
| W/M 上卡 | 76.29 | 76.42 | 76.29 | 76.29 |
| 动量与筛行阈值 | 6.16 | 2.95 | 8.58 | 5.65 |
| 五轮归一化与通信 | 32.41 | 33.54 | 32.42 | 33.54 |
| 最终归一化与 FP8 写回 | 13.67 | 2.76 | 13.68 | 2.76 |
| W/M 回主机 | 76.22 | 76.23 | 76.22 | 76.23 |
| CPU 刷新 BF16 查表副本 | 12.50 | 12.62 | 12.39 | 12.76 |

两张表的写回阶段各省约 **10.9 ms**，五轮归一化各增加约 **1.12 ms**。动量与筛行阶段每表再省约 3 ms。第 4 层准备区间还包含各 rank 到达阈值 AllReduce 的等待，拆到单核时应查看时间线中各自的动量核。双向 W/M 搬运每表仍约 152.5 ms。

另取第 18 步用 Ascend Profiler 采集 rank 0 的完整训练步。每张表的更新窗口从首个大块 DMA 开始，到最后一个大块 DMA 结束。两组每表都出现 30 个超过 1 ms 的 DMA 任务和 6 次 HCCL AllReduce，归约载荷为 1 个 FP32 标量加 5 个各含 256 个 FP32 的向量。两个表的设备窗口分别由 **204.64 → 191.71 ms** 和 **206.86 → 194.57 ms**。官方核·卸载的第 1 层写回可见约 6.66 ms 的 finalize，后接权重转换、AXPY、clamp 和 FP8 转换。双融合·卸载对应一个约 2.76 ms 的 writeback 核。[官方核·卸载设备时间线](validation/sinkhorn_ptb_trace_baseline.csv) · [双融合·卸载设备时间线](validation/sinkhorn_ptb_trace_fused_prepare_writeback.csv)

这次时间线捕获用于归因。先前 256 步的整步吞吐和显存峰值来自关闭 profiler 的训练运行，包含完整主干、两张表的更新和搬运。约 9.23 GB 的显存差来自分配器峰值，这次设备时间线记录了核与 DMA 的执行时间。[256 步训练与计时口径](SINKHORN_PTB_VALIDATION.md#计时与数值口径)

在这个四卡训练入口中，官方核的执行时间可以从同一条 rank 0 时间线单独读出。第 1 层的 momentum、五次 step 合计、五次 step_reduce 合计、finalize 分别为 3.141、32.014、0.008、6.662 ms。第 4 层分别为 3.098、32.005、0.009、6.631 ms。这些数值只累计对应设备核的任务时长。筛行、HCCL、FP8 写回和主机搬运均由训练脚本调度，分别出现在 trace 的其他任务里。[四卡官方核·卸载设备任务](validation/sinkhorn_ptb_trace_baseline.csv)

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

12 月 16 日的 PIPE 版沿用同一组用例，把上面命令中的 `--ai-core=off` 改为 `--ai-core=on --aic-mode=task-based --aic-metrics=PipeUtilization`。预热运行和带采集的运行各有 5 个用例通过。

### 双表 PTB profiling 的复现方式

在 PTB 环境中，先设置数据目录、模型目录、结果 JSON 和 trace 目录。脚本以相同顺序回放最后 5 个 batch 来采事件，再单独采一条时间线。[PTB 环境和输入](SINKHORN_PTB_VALIDATION.md#复现)

```bash
npu-run submit 4 --minutes 20 -- torchrun --standalone --nproc-per-node=4 \
  validation/validate_sinkhorn_ptb.py --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" \
  --steps 12 --valid-batches 1 --output "$PROFILE_JSON" --trace-dir "$TRACE_DIR" --pipe
```
