# SinkhornMomentum 实验报告

先选要回答的问题。两阶段都用了六层、双表和四卡，但**训练循环、主干算子和表的搬运范围不同**。只能在同一阶段、同一负载内计算收益。

| 阅读入口 | 谁执行训练步 | 四卡结果怎么看 |
|---|---|---|
| [第一阶段：模拟测试](#第一阶段模拟测试) | 项目自写训练循环，复用模型代码 | 比较计算核和放置方式。双融合·不卸载 734.05 ms，双融合·卸载 936.37 ms（均为 Ascend C） |
| [第二阶段：接入 FSDPTurbo](#第二阶段接入-fsdpturbo) | 主仓训练器负责反向、裁剪和更新 | 本步稀疏更新，双融合·卸载 130.29 ms/步；180 步对主仓 Adam 两次训练的 loss 最大绝对差分别为 0.01091、0.01478 |

## 第一阶段：模拟测试

[单表算子](#单表扩卡与峰值) · [六层双表整步](#双表整步) · [正确性与采样](#正确性与-mindstudio) · [模拟复现](#复现环境与命令)

本阶段的单表测试只计优化器更新；双表测试才计完整模拟训练步。卸载方案每步往返整个本地分片的 W 和 M，计入跨步流水排空。

2026-12-25，单机 Ascend 950DT。[逐步看双列图](SINKHORN_FUSED_IMPLEMENTATION.md) · [原始记录](validation/review-20261225-ends) · [离线校验](validation/verify_sinkhorn_review.py)

| 比较项 | A 官方核·不卸载 | B 双融合·不卸载 | C 双融合·卸载 |
|---|---|---|---|
| W/M 跨步位置 | NPU 显存 | NPU 显存 | 主机内存 |
| 前向 | NPU 取 FP8 行转 BF16 | NPU 取 FP8 行转 BF16 | CPU 取 BF16 查表副本 |
| 持有者合并梯度 | NPU 按行累加 FP32 | NPU 按行累加 FP32 | CPU 按行累加 FP32 |
| 更新输入 | FP8 W、FP32 M、BF16 G | FP8 W、FP32 M、BF16 G | FP8 W、FP32 M、BF16 G |
| 设备更新 | DeepSeek 四类原核＋两个 TileLang 适配核 | 融合准备、重建方向、融合写回 | 融合准备、重建方向、融合写回 |
| 准备阶段 | 每块 16 行，先生成 A，再独立求行长度 | 每块 16 行，逐行算新 M、A 和长度 | 每块 16 行，逐行算新 M、A 和长度 |
| 五轮中每核怎样读矩阵 | 每次读 1 行 A | 每次读 16 行 G 和新 M | 每次读 16 行 G 和新 M |
| 五轮中每次怎样算行长度 | 一行一次开方、求倒数 | 每块最多 16 行一起开方、求倒数 | 每块最多 16 行一起开方、求倒数 |
| 筛行和列统计 | 1 次标量＋5 次向量求和 | 1 次标量＋5 次向量求和 | 1 次标量＋5 次向量求和 |
| 最后按行归一化 | 逐行算系数 | 每块最多 16 行一起算系数 | 每块最多 16 行一起算系数 |
| 写回规则 | FP32 减法、限幅、单位尺度 FP8 | FP32 减法、限幅、单位尺度 FP8 | FP32 减法、限幅、单位尺度 FP8 |
| 整片 W/M 往返 | 无 | 无 | 单槽跨步流水，计入排空 |

A 的外部适配与 B/C 共用门槛、掩码、行列缩放初始化、通信与零列保护；A 的独立行范数核和权重更新核对齐融合版本的运算顺序。B/C 各有两种后端，**三种方案，五个运行组合**。A → B 固定放置和训练路径，B → C 固定实现后端。不能把 B → C 的全部变化都算成传输开销。

### 单表扩卡与峰值

[单卡](validation/review-20261225-ends/operator1.json) · [双卡](validation/review-20261225-ends/operator2.json) · [四卡](validation/review-20261225-ends/operator4.json) · [测试代码](validation/benchmark_sinkhorn_backends.py)

每个卡数都单独用 torchrun 启动对应数量的进程，每进程一张卡。每个输入、每个实现预热 5 次，计时 30 次；按三个实现循环轮换起跑位置。每次从相同 W/M/G 重放，初态复制和同步在计时外。对每个样本取最慢卡，再算中位数 P50 和升序第 29 项 P95。设备时间来自同一流的 NPU Event，包含真实跨卡归约。墙钟含调用与末尾同步。峰值另做无重放缓存、无 profiler 的单次测量，取各卡最大值。显存按十进制 GB。

**四卡满尺寸稠密输入，单表、每卡 3,000,320 行 × 256。** 这里不含模型和主机搬运，C 与相同后端的 B 执行相同更新，在整步表里测 C。

| 方案 | 实现 | 准备 P50 ms | 五轮 P50 ms | 写回 P50 ms | 设备全段 P50 / P95 ms | 同步墙钟 P50 ms | 单卡张量峰值 GB |
|---|---|---:|---:|---:|---:|---:|---:|
| 官方核·不卸载 | TileLang | 4.56 | 32.40 | 8.43 | 45.37 / 45.51 | 45.60 | 11.537 |
| 双融合·不卸载 | TileLang | 2.90 | 6.41 | 2.28 | 11.60 / 11.72 | 11.86 | 5.421 |
| 双融合·不卸载 | Ascend C | 3.02 | 6.36 | 2.53 | 11.89 / 12.06 | 12.16 | 5.421 |

同为 TileLang，A → B 设备全段 P50 少 **33.77 ms（74.4%）**，每卡少 **6.12 GB**。准备、五轮和写回都更快。节省最多的是五轮归一化：32.40 → 6.41 ms。双融合的两种后端在五轮归一化中都按 256 行分工、四级缓冲、每块调用一次向量函数，最多 16 行一起开方、求倒数。写回也合算最多 16 行的系数。各段 P50 不能直接相加。[准备和写回分开选型](HISTORY.md)

#### 命中行、非零梯度行和过筛行

前向读过叫命中，多个贡献相抵后未必有非零梯度。合成实验直接控制非零梯度，不模拟哈希命中。即使本步 G 为零，候选方向仍有 0.9025 × 旧 M，所以有历史动量的行也可能过筛。按 750,080 行为一块，固定种子 1541 重复同一块；其中 450 行约 0.06%，56,256 行约 7.5%。前 256 个活跃行使用单位阵方向，保证确有 FP8 变化。

| 每卡非零 G / 过筛 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|
| 0.06% / 0.06% | 45.37 | 11.61 | 11.91 |
| 0.06% / 7.5% | 45.38 | 11.61 | 11.89 |
| 0.06% / 90% | 45.37 | 11.60 | 11.88 |
| 90% / 90% | 45.38 | 11.59 | 11.88 |
| 100% / 100% | 45.37 | 11.60 | 11.89 |

四卡、固定每卡行数，设备全段 P50，ms。三者都扫描整个分片，过筛比例变化对这段时间影响小。**不能由此推断卸载训练也不受影响**：CPU 需要按过筛行刷新 BF16 查表副本；本轮五档只覆盖设备计算。

#### 固定整表和固定每卡是两个问题

同一档 0.06% 非零 G、7.5% 过筛。各列是设备全段 P50，ms。1 卡一行是两条曲线的共同起点。

| 固定量 | 卡数 | 每卡行数 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|---:|---:|
| 共同起点 | 1 | 3,000,320 | 44.66 | 11.45 | 11.75 |
| 整表 | 2 | 1,500,160 | 22.79 | 5.94 | 6.08 |
| 整表 | 4 | 750,080 | 11.59 | 3.15 | 3.21 |
| 每卡 | 2 | 3,000,320 | 45.11 | 11.57 | 11.86 |
| 每卡 | 4 | 3,000,320 | 45.38 | 11.61 | 11.89 |

固定整表时，B 的 TileLang 设备段从单卡 11.45 ms 到四卡 3.15 ms，加速约 3.64 倍。固定每卡时，四卡合计处理四倍的行。不同卡数使用的物理设备见各文件 `cards`；均为单机，不外推到跨机或整网。

### 双表整步

[单卡](validation/review-20261225-ends/ptb1.json) · [双卡](validation/review-20261225-ends/ptb2.json) · [四卡](validation/review-20261225-ends/ptb4.json) · [训练驱动](validation/benchmark_sinkhorn_overlap.py)

六层主干、宽 256，T1/T4 分别用原检查点索引 1/14 的切片初始化。每卡每表 3,000,320 行，每卡每步 4 × 128 个 PTB 预测目标。每个组合独立重建相同初态，默认步长 0.00018，每组 36 步，去掉前 6 步，随后连续计时 30 步，末尾等待回传和刷新全部完成。**均步 = 各卡窗口墙钟最大值 ÷ 30**。它与单步 P50 的口径不同。主对照在 1 卡依次 A、B TileLang、B Ascend C、C TileLang、C Ascend C，2/4 卡按相反的启动顺序依次测。这里的顺序是五个运行组合的先后，不是模型的前向和反向。主表统一取各卡数首个完整通过的窗口，复测不混入均值。

| 方案 | 后端 | 单卡均步 ms | 双卡均步 ms | 四卡均步 ms | 四卡单步 P50 / P95 ms | 四卡单卡张量峰值 GB |
|---|---|---:|---:|---:|---:|---:|
| 官方核·不卸载 | TileLang | 788.37 | 801.01 | 802.13 | 800.28 / 811.39 | 17.122 |
| 双融合·不卸载 | TileLang | 717.40 | 736.82 | 735.25 | 732.98 / 746.06 | 11.266 |
| 双融合·不卸载 | Ascend C | 717.85 | 739.01 | 734.05 | 731.56 / 744.87 | 11.266 |
| 双融合·卸载 | TileLang | 859.43 | 894.31 | 932.15 | 928.56 / 949.49 | 7.427 |
| 双融合·卸载 | Ascend C | 859.80 | 898.09 | 936.37 | 933.70 / 956.43 | 7.427 |

- 四卡 TileLang，A → B：每步少 **66.88 ms（8.34%）**，每卡少 5.86 GB。
- 四卡 TileLang，B → C：每步多 **196.90 ms（26.8%）**，每卡再少 3.84 GB。C 每卡每步往返约 15.36 GB 的 W/M。[跨步流水](SINKHORN_OVERLAP.md)
- 四卡 Ascend C，B → C：每步多 **202.32 ms（27.6%）**，每卡再少 3.84 GB。A 只用 TileLang。

#### 单表省下的时间，怎样对应到整步？

四卡，先比较同为 TileLang 的前两列，再看 B 的 Ascend C 实现。两张表**依次更新**，因此时间可以粗略按两次估计，但两张表能复用临时空间，峰值不能乘二。差值和比例先按原始数据计算，再四舍五入。

| 计时范围 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|
| 稠密单表更新，设备 P50 | 45.37 ms | 11.60 ms | 11.89 ms |
| 训练中梯度就绪至更新结束，墙钟 P50 | 93.07 ms | 25.59 ms | 26.20 ms |
| 六层双表完整训练步，窗口均值 | 802.13 ms | 735.25 ms | 734.05 ms |

同为 TileLang，单表省 33.77 ms，两次粗估省 67.54 ms。训练里从梯度就绪到更新结束，实测少 67.48 ms，这段还包括主干 AdamW。整步均值少 66.88 ms，包含前向、反向、梯度归并等。三种口径的输入、计时边界和统计方法不同。主表中每个组合各取一个完整窗口，不能把这些差额精确分摊给单个核。

#### 如何看共享机上的波动

**这次只改写回，能让整步快多少？** 与上一版在同一张卡交替测 80 次，稠密单表写回 P50：TileLang 2.762 → 2.274 ms，Ascend C 2.963 → 2.500 ms。两张表依次更新，按两次写回粗估，约省 0.9～1.0 ms/步。这个量级小于单步波动，不能把两轮训练均值的差直接归给这次改动。上面 A → B 的数字是**整套双融合**相对官方核的收益。[分项测试与原始记录](HISTORY.md)

四卡整步计时期间未观察到同卡其他进程。各组取完整窗口，不在不同窗口之间挑单项，也不根据小幅差距断言某种语言更快。共享主机上的采样不等于独占设备复测。

**双卡整步单列两轮。** 首轮测官方核时在 0 号卡上观察到其他进程。整组换卡复测时未观察到同卡其他进程，但有慢步。下表不合并两轮，主表按统一口径取首轮。两轮逐步 loss 和末步状态摘要相同。

| 双卡方案 | 后端 | [首轮均步 ms，0、1 卡](validation/review-20261225-ends/ptb2.json) | [复测均步 ms，4、5 卡](validation/review-20261225-ends/ptb2_repeat.json) | 复测单步 P50 / P95 ms |
|---|---|---:|---:|---:|
| 官方核·不卸载 | TileLang | 801.01 | 838.95 | 806.90 / 932.96 |
| 双融合·不卸载 | TileLang | 736.82 | 810.83 | 737.07 / 935.10 |
| 双融合·不卸载 | Ascend C | 739.01 | 733.87 | 731.86 / 737.34 |
| 双融合·卸载 | TileLang | 894.31 | 905.57 | 905.61 / 968.93 |
| 双融合·卸载 | Ascend C | 898.09 | 892.80 | 888.32 / 924.79 |

例如双融合·不卸载 TileLang 复测的单步中位数为 737.07 ms，P95 达到 935.10 ms，窗口均值为 810.83 ms。两轮卡号和共享主机负载不同，不能用双卡样本给后端排性能名次。

### 正确性与 MindStudio

- 每组计时前另做全量对照。四卡满尺寸每档 3,072,327,680 个权重字节，B 两种后端相对 A 的权重字节差、动量数值差和掩码差均为 0，并检查实际权重变化、非有限值和预期过筛行数。按卡数分别比较，未假设跨卡数逐位相同。
- 六层训练在同卡数、同批次中，五次运行逐步全局平均 loss 和末步主干、各表 W/M/掩码的全量字节摘要一致。排空后，C 的两张 BF16 查表副本逐元素等于 FP8 权重的解码值。[两档步长、边界和独立加载测试](SINKHORN_PRECISION.md)。
- [下载四卡 rank 0 的 MindStudio 包](validation/review-20261225-ends/mindstudio.zip)。三个目录分别有 `ascend_pytorch_profiler_0.db` 和 `kernel_details.csv`。打开 Stream 61，`official` 看任务 72965/72966（动量、行长度）、73061/73062（finalize、更新 W）；`tilelang` 看 73094/73189（融合准备、融合写回）；`ascendc` 看 73221/73316（Phase0、Phase2），中间搜索 `balanceRows`、`reduceColumns`。注意：三个 CSV 各有 7 条 `hcom_allReduce`。动量核前的一条是测试驱动的 `dist.barrier()`，表更新内是筛行 1 次、列平方和 5 次。采样独立于计时，每份采样的解析器均提示有 4 条不完整内存记录，峰值取框架单独测量。库通过 SQLite 完整性检查。

[单独验证 DDR 映射搬运](SINKHORN_OVERLAP.md#映射-ddr把-t4-的搬入交给向量核)：两微批累积，使用主仓全局裁剪；与本阶段双表整步的训练窗口不同。

### 复现环境与命令

以下命令仅复现 12 月 25 日的模拟测试。

单机 Ascend 950DT，CANN 9.2.1，PyTorch 2.10.0、torch_npu 2.10.0.post7、TileLang 0.1.16，[TileKernels 370fc7f](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18)、[FSDPTurbo 9b22bb4](https://gitcode.com/sparse/FSDPTurbo/tree/9b22bb4e929ba85b53a7713181630e83a61058fa)。每进程绑 4 个 CPU 核。主机共享。部分任务同时运行在不同 NPU 上；卡号见各份记录的 `cards`。双卡边界和放大步长测试期间观察到同卡其他进程，这两项只判正确性，不计性能。每个卡数组内的五个组合依次运行。单卡对本地分片初始化做了适配。使用英文 PTB 和 DeepSeek-V4.1-Flash-1017 的两张表切片；初始化及输入摘要见 JSON。未执行真实全局裁剪、微批累积、溢出跳步和断点恢复。

先激活隔离环境，设置 `PYTHONPATH` 指向以上两个固定源码版本，`PTB_DATA` 和 `DS_CHECKPOINT` 指向语料和检查点，`OUT` 指向新的输出目录。核编译不需要占卡。

```bash
export TILELANG_DEFAULT_TARGET=ascend OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export ENGRAM_ASCENDC_LIB="$OUT/sinkhorn.so"
python validation/sinkhorn_ascendc.py "$ENGRAM_ASCENDC_LIB"
```

按机器规则取得相应设备后运行。若有卡池，先检查 `npu-run status`，通过 `npu-run submit` 或有效租约内的 `npu-run run` 启动下列负载。下例是四卡。单表和六层双表分别测 1、2、4 卡；单卡去掉 `--reverse`。只有四卡单表附加 `--profile`，独立采样不计入设备时间。边界及放大步长检查测 2、4 卡。核对独立 Ascend C 时，只在 `PYTHONPATH` 中保留 FSDPTurbo 源码路径，最后一条命令改为单卡、去掉 `--reverse`、追加 `--ascendc-only`，输出改名为 `native_only.json`。

```bash
P=4
torchrun --standalone --nproc-per-node="$P" validation/benchmark_sinkhorn_backends.py \
  --output "$OUT/operator$P.json" --profile "$OUT/traces"
torchrun --standalone --nproc-per-node="$P" validation/benchmark_sinkhorn_overlap.py \
  --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --check-changes --reverse --output "$OUT/ptb$P.json"
torchrun --standalone --nproc-per-node="$P" validation/check_sinkhorn_backends.py --output "$OUT/edge$P.json"
torchrun --standalone --nproc-per-node="$P" validation/benchmark_sinkhorn_overlap.py \
  --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --live --reverse --steps 5 --warmup 1 --output "$OUT/live$P.json"
```

测试时 `npu-run status` 与 `pool` 均不可达，系统的 npu-pool 服务 inactive/disabled。按本机当时约定在启动前确认卡空闲，运行中记录同卡进程；不能把此前的卡号当成可直接使用的设备。

无设备复核：`python3 -B validation/verify_sinkhorn_review.py`。程序从逐卡记录重算分位数和均步，检查结果字段与配对摘要，不能从摘要重建原张量。

### 自写循环的主干对照

12 月 26 日的兼容性检查使用 [主仓 1151be9](https://gitcode.com/Ascend/FSDPTurbo/tree/1151be92ba7eaf894744f61f1206b36f93b927ba) 的模型和优化器，仍由实验脚本执行训练循环。四卡六层、PTB 双表，每卡每表 3,000,320 行；与[主仓训练器基线](#fsdpturbo-主仓-a5-卸载基线)分开看。这里不计算 Sinkhorn 加速比。

[驱动](validation/benchmark_fsdp_host_ptb.py)使用主仓模型和优化器，主干参数复制，驱动负责平均梯度、全局裁剪、调用更新。两组均使用 A5 的 BF16 输出头、Triton 位置编码、Ascend C mHC、eager 路由和门控、ElasticBuffer 查表和反向、AdamW + ActiveRowAdam、余弦调度和全局裁剪 1.0。A5 的 Ascend C SparseFlashMla 要求注意力头宽 512，反向使用窗口 128。表宽一直是 256。

| 注意力配置（头宽 / 旋转维度 / 窗口） | 均步 ms | 每步 P50 / P95 ms | 已分配 / 预留峰值 GB | 30 步中触发裁剪 |
|---|---:|---:|---:|---:|
| [A5 默认算子，Ascend C，512 / 64 / 128](validation/review-20261226-fsdpturbo/a5default4.json) | 126.47 | 126.96 / 138.93 | 0.439 / 0.533 | 26 |
| [原小模型，eager，64 / 32 / 129](validation/review-20261226-fsdpturbo/a5original4.json) | 122.54 | 124.06 / 135.20 | 0.444 / 0.545 | 25 |

此前的 [741.59 ms](validation/review-20261226-fsdpturbo/host4.json) 和 [开启裁剪的 743.27 ms](validation/review-20261226-fsdpturbo/clip4.json) 使用 PyTorch `host_offload`、eager mHC 和位置编码、另一套主干精度和训练配方，仅作兼容记录。前面的 Sinkhorn 三方案又使用另一份框架源码和主干配置。不能将不同组的整步时间相减，归因于单个算子、卸载或优化器。

---

## 第二阶段：接入 FSDPTurbo

[框架双列图](SINKHORN_FUSED_IMPLEMENTATION.md#接入-fsdpturbo从查表到写回) · [四卡主对照](#fork-四卡卸载对照) · [逐步精度与裁剪](#逐步精度与裁剪) · [稀疏分段与全尺寸推算](#稀疏分段与全尺寸推算) · [优化前的分段回放](#固定输入开销在哪里) · [接入复现](#小表验证和复现) · [八卡进度](#八卡训练进度)

本阶段看的是 **FSDPTurbo 训练器中的表更新**。查表和反向使用 ElasticBuffer，全局梯度裁剪后才更新。两种 Sinkhorn 后端使用相同的本步梯度行。四卡是缩比训练，八卡的两套配置另列启动状态。单表回放仅用于定位瓶颈，不是训练步。

### Fork 四卡卸载对照

#### 动态分核对照

**只改变 Ascend C 的归一化核，框架卸载路径不变。** 采用[保序动态分核](SINKHORN_FUSED_IMPLEMENTATION.md#动态分核16-行和-256-行分别管什么)：仍按 256 行划批，启动核数取 64 与批数的较小值。卡内汇总只读这些核的部分和，不改非空行之间的 FP32 加法顺序。与[原版 d4630ea](https://gitcode.com/pengshihao/FSDPTurbo/commit/d4630eabec7434388f270edb9190d823ee89ddee)相比，[当前 Fork 3eace2c](https://gitcode.com/pengshihao/FSDPTurbo/commit/3eace2c7fc1a677d7a74b71a14ee76281dcd57a7)只改了设备核启动和特性说明。下面均为单表；看本次新增收益要对比后两列，看整个双融合实现的优势才对比首尾两列。

**单轮本地归一化。** 把一轮行归一化及卡内列归约的两个设备核放进独立测试图。官方核直接用 DeepSeek 原始的 step 和 step_reduce，读取已准备的 A；两版 Ascend C 从 G 和新 M 重建 A。共同预分配缓冲区。每张图内连续执行 20 份相同输入，用独立行系数，NPU Event 总时长除以 20。这里没有全局筛行、跨卡求和、列系数更新、准备或最终写回。为避免主机逐次发起主导微秒计时，仅微基准进程用 `TASK_QUEUE_ENABLE=1`，不修改训练配置。

[第一轮](validation/review-20261229-balance/ordered_local.json)，单位 µs，每格为 P50 / P95，末列按 P50 算。

| 每卡行数 | 官方核 TileLang | 双融合 Ascend C 原版 | 双融合 Ascend C 保序动态 | 比官方少 / 比原版少 |
|---:|---:|---:|---:|---:|
| 1,794 | 30.82 / 31.15 | 10.54 / 10.94 | 9.36 / 9.61 | 69.6% / 11.2% |
| 9,870 | 30.93 / 31.34 | 10.62 / 11.06 | 10.08 / 104.45 | 67.4% / 5.0% |
| 71,299 | 180.57 / 180.86 | 36.11 / 97.86 | 36.15 / 73.23 | 80.0% / −0.1% |
| 86,933 | 215.23 / 215.64 | 43.07 / 118.38 | 43.04 / 74.91 | 80.0% / 0.1% |

1,794 行时只需 8 个核，9,870 行时只需 39 个核。这两档减少了空核和无效归约。大档仍用全部 64 核，和原版是同一个分工，约 80% 的局部降幅来自既有双融合实现，不能归给本次分核。9,870 行的动态版有两次长尾，不能声称每档 P95 都优于官方。

[第二轮换种子复测](validation/review-20261229-balance/ordered_repeat.json)，按行数从小到大，保序版 P50 分别为 9.34、10.03、36.08、43.01 µs；P95 分别为 9.51、109.41、120.99、135.00 µs。9,870 行档长尾再次出现，原因未定位；同档官方核 P95 为 30.99 µs。单轮是图内重复执行的平均时间，不能乘 5 代替训练中的五轮耗时。

**完整设备更新。** [原训练队列模式的独立回放](validation/review-20261229-balance/ordered_device.json)，单位 ms，每格 P50 / P95。W、M、G 已在 HBM。主机墙钟从发起更新到设备完成，含准备、筛行、五轮归一化、最后归一化及写回、六次跨卡求和及等待。官方路径包括适配的行范数和更新核，使用相同阈值、列保护与学习率。这里没有 CPU 稀疏行提取、回传或主干训练。

| 每卡行数 | 官方核 TileLang | 双融合 Ascend C 原版 | 双融合 Ascend C 保序动态 | 保序动态比官方 P50 少 |
|---|---:|---:|---:|---:|
| 1,794 | 2.625 / 3.554 | 2.459 / 3.231 | 2.450 / 3.310 | 6.68% |
| 9,870 | 2.481 / 3.087 | 2.321 / 3.027 | 2.299 / 3.226 | 7.34% |
| 71,299 | 2.713 / 3.555 | 2.451 / 3.169 | 2.414 / 3.299 | 11.04% |
| 86,933 | 2.738 / 3.121 | 2.464 / 3.274 | 2.454 / 3.498 | 10.38% |

保序动态比双融合原版的完整设备 P50 仅少 0.38%～1.51%，小于部分档位的波动，不据此承诺整网收益。9,870、86,933 行时完整设备 P95 也高于官方。主张限于四档本地归一化及完整设备更新的中位数。此前 130.29 ms 是 d4630ea 的训练步，不能据此推算新版本每步快了多少。

**测量与精度。** 四卡 0–3 同行数合成输入，保留显式零行、未过筛行和全零列，轮换三种实现全部六种顺序。局部图预热 3 次，完整调用预热 6 次；每组各取 36 个样本，每轮先取四卡最大，再取中位数和按升序第 35 项。性能窗口未观察到其他同卡进程，轮询无法排除短时干扰。[检测到同卡进程的记录](validation/review-20261229-balance/ordered_contended.json)只核验精度。

保序版对照五轮 r、c 和跨卡列平方和的最大相对差均为 0，最终 FP8 W、FP32 M 和过筛掩码逐位一致。另测 14 组空分片和尾块边界、3 档步长 × 4 档行数。在 [Fork 四卡六层双表 180 步校验](validation/review-20261229-balance/ordered_shadow.json)中，按同一份裁剪后梯度独立复算，1,440 次 BF16 查表权重及 FP32 动量检查均逐位一致。该组末步 loss 为 6.146939，含额外参考计算，只验精度。

**为什么放弃均分 16 行块？** [实测](validation/review-20261229-balance/uniform_local.json) 1,794 行时，给全部 64 个核分任务只需 5.39 µs；71,299 行时为 31.41 µs。代价是重新分组改变 FP32 的加法顺序。[这一版 180 步真实梯度](validation/review-20261229-balance/uniform_shadow.json)的 1,440 次校验都通过，[另一组随机输入](validation/review-20261229-balance/uniform_device.json)也通过，但不能保证所有输入逐位一致。

种子 2847、每卡 71,299 行时，在 73,010,176 个 FP8 元素中有 **1 个不同**。位置为卡 0 打包行 10108、第 27 列（均从 0 编号）。复现时使用同一份 A 和同一个 DeepSeek finalize、同一个权重适配核，只替换五轮归一化后得到的缩放系数，即可重现差异。[复现脚本](validation/check_balance_rounding.py) · [该元素的原始记录](validation/review-20261229-balance/rounding.json)

| 来源 | 最终列系数 c | 方向分量 | FP32 更新值（主机复算） | 实际 FP8 写回 |
|---|---:|---:|---:|---:|
| 官方核 | 2.414915734 × 10⁻⁸ | 3.255206585 | −0.014648436569 | −0.013671875 |
| 均分 16 行块 | 2.414916089 × 10⁻⁸ | 3.255207062 | −0.014648437500 | −0.015625 |

两个 FP8 数的中点是 −0.0146484375。约 9.31 × 10⁻¹⁰ 的 FP32 差别导致一次相邻档位差异，动量和掩码没有差异。保序动态版在相同种子、相同行数下消除了这个反例。[保序加核内预取的对照](validation/review-20261229-balance/pipeline_local.json)在 1,794 行下是 9.34 µs，和简版 9.36 µs 接近，不为此增加设备流水代码。

**可回溯性。** [设备对照驱动](validation/benchmark_dynamic_balance.py) · [离线复核](validation/verify_dynamic_balance.py) · [开发规范自检](validation/review-20261229-balance/guide.md)。实验归档中的 `official`、`ref256`、`candidate_run` 依次表示官方核、原版和文件名指示的候选核。两种未采用的实现只保留为实验差分：[均分版](validation/review-20261229-balance/uniform.patch)、[保序加核内预取](validation/review-20261229-balance/pipeline.patch)。不在产品中添加开关。

**怎样复现。** 使用 [FSDPTurbo 训练环境](#复现四卡)的 CANN 9.3.0、PyTorch 2.10.0、TileKernels 370fc7f。先在本仓根目录生成两个独立实验库。正式实现不设分核开关，旧版取自本仓 78d6ab2；两版都走同一启动包装。每次在获准独占的四张卡上执行，路径不得已有同名结果。设置 `FSDP_SRC` 为 Fork 3eace2c。以下命令不包含调度器前缀。

```bash
export PYTHONPATH="$FSDP_SRC:$TILEKERNELS_ROOT:$PYTHONPATH"
export TILELANG_DEFAULT_TARGET=ascend HCCL_ALGO='reducescatter:sole{mesh}'
git show 78d6ab2:validation/sinkhorn_ascendc.asc > "$OUT/ref256.asc"
bisheng -O2 -fPIC -std=c++20 -mllvm -cce-aicore-dcpreload-args=false --npu-arch=dav-3510 -shared "$OUT/ref256.asc" -o "$OUT/ref256.so" -lascendcl
python validation/sinkhorn_ascendc.py "$OUT/equal16.so"
bench() {
    torchrun --standalone --nproc-per-node=4 validation/benchmark_dynamic_balance.py \
      --baseline "$OUT/ref256.so" --candidate "$OUT/equal16.so" "$@"
}
TASK_QUEUE_ENABLE=1 bench --seed 2847 --output "$OUT/local.json"
TASK_QUEUE_ENABLE=2 bench --seed 3171 --output "$OUT/device.json"
TASK_QUEUE_ENABLE=1 bench --seed 8137 --output "$OUT/repeat.json"
TASK_QUEUE_ENABLE=2 torchrun --standalone --nproc-per-node=4 validation/benchmark_fsdp_a5_trainer.py \
    --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --steps 180 --sinkhorn --shadow --output "$OUT/ordered_shadow.json"
# 可选：只在输出目录重建均分候选，复现舍入反例
patch -o "$OUT/uniform.asc" validation/sinkhorn_ascendc.asc < validation/review-20261229-balance/uniform.patch
bisheng -O2 -fPIC -std=c++20 -mllvm -cce-aicore-dcpreload-args=false --npu-arch=dav-3510 -shared "$OUT/uniform.asc" -o "$OUT/uniform.so" -lascendcl
TASK_QUEUE_ENABLE=1 torchrun --standalone --nproc-per-node=4 validation/check_balance_rounding.py \
    --candidate "$OUT/uniform.so" --output "$OUT/rounding.json"
# 离线重算仓内归档
python3 -B validation/verify_dynamic_balance.py
```

#### 稀疏选行基线（动态分核前）

**2026-12-29 · 本步稀疏更新。** FSDPTurbo 的三组实现都只取合并后的本步梯度行号。此前命中过、本步没有梯度记录的行，W 和 M 原样保留，不给 A 补一行由旧动量产生的方向。行号存在但梯度全零，仍更新 M 并筛行。稀疏的是本步的计算、搬运和写回，CPU 仍保存完整动量。此处与主仓 ActiveRowAdam 对齐的是选行规则。DeepSeek 公开核无法确认其训练端如何处理缺席行。

**测什么。** 同一批四卡 0–3，FSDPTurbo 的 DeepseekV41Trainer，PTB 六层双表缩比训练，层索引 1、4，表初始化取自 DeepSeek-V4.1-Flash-1017 的第 1、14 层切片。每卡每表 3,000,320 个物理行，宽 256，每步共 2,048 个预测目标。主干 AdamW、ElasticBuffer、全局梯度裁剪（1.0）、调度和 FSDP/EP/VP=4 不变。相同种子 1541，独立启动，均用 180 步余弦调度。旧规则从 19ea76a 独立检出重跑；不可与 36 步调度逐步相减。

#### 逐步精度与裁剪

以[双融合·卸载 Ascend C](validation/review-20261229-sparse/sparseAC.json)第一次训练为参照。180 步都计入 loss；每步取两个日志里同一步的 loss 相减再取绝对值。四卡记录的是相同的全局 loss，只计一次。参照末步 6.156468，46 步触发裁剪。

| 独立训练对照 | 平均绝对差 | 最大绝对差（步号） | 末步 loss | 末步绝对差 | 裁剪步数 |
|---|---:|---:|---:|---:|---:|
| [主仓·卸载 ActiveRowAdam](validation/review-20261229-sparse/sparseAdam.json) | 0.003245 | 0.010910（42） | 6.152027 | 0.004442 | 46 |
| [官方核·卸载 TileLang，同样稀疏选行](validation/review-20261229-sparse/sparseDS.json) | 0.004207 | 0.015403（75） | 6.151322 | 0.005146 | 44 |
| [双融合·卸载 Ascend C，旧版历史行补零](validation/review-20261229-sparse/origHistory.json) | 0.002593 | 0.012879（38） | 6.155911 | 0.000557 | 45 |
| [双融合·卸载 Ascend C，同版本复跑](validation/review-20261229-sparse/sparseRepeat.json) | 0.003762 | 0.014696（75） | 6.151094 | 0.005374 | 48 |
| [主仓·卸载 ActiveRowAdam，复跑](validation/review-20261229-sparse/sparseAdamRetry.json) | 0.002785 | 0.014782（81） | 6.152802 | 0.003667 | 49 |

**为什么不能把它当作算子误差？** 主仓没有开启确定性训练。参照组在第 30 步出现一次裁剪前全局梯度范数 15.6632，官方核组同一步为 0.9942，随后两组训练轨迹明显拉开。同一 Ascend C 版本复跑没有复现该尖峰，两次训练的 loss 最大差也达到 0.014696，同样出现在第 75 步。跨后端差异与这次同后端波动在同一量级。 这里只能说明本次短跑的差异尺度，不能归因于某个核、证明长期收敛相同，或沿用此前 36 步的最大差当容差。

**同一份梯度，算子是否一致？** [单独的校验组](validation/review-20261229-sparse/sparseShadow.json)从训练器取同一份全局裁剪后的稀疏梯度。在另一份权重和动量上用 DeepSeek 四类 TileLang 核及两处适配复算，不把参考值写回训练。每步比较所有曾出现的行，包括本步缺席的历史行。180 步 × 4 卡 × 2 表 = **1,440 次**，BF16 权重与 FP32 动量逐位一致。这里的历史集合只用于检查。校验组额外执行参考计算，不能用于计时。

**稀疏到什么程度？** 下表是四卡两表相加后的行数；同一表内的重复行号已合并。下游筛行看 A 的长度，和有无梯度记录是两次判断。历史并集由校验组跟踪，末步与旧版实际保存的行标记总数一致。

| 步号 | 本步打包 | 其中过筛 | 历史并集（旧规则打包） |
|---:|---:|---:|---:|
| 1 | 14,439 | 14,319 | 14,439 |
| 36 | 13,915 | 13,847 | 407,516 |
| 180 | 13,899 | 13,844 | 1,589,718 |

前 36 步平均 14,327 行，末 36 步平均 14,349 行。第 180 步只需处理旧版的 **0.87%**。校验组累计观察到 18,632 行次在转为 BF16 后梯度全零，这些行都有梯度记录，仍进入更新。这里没有据此推断它们在 FP32 下原本就为零，也没有把过筛数当作权重位模式发生变化的行数。

**计时只取未观察到同卡进程的窗口。** 预热 6 步，后 174 步取最慢卡总墙钟除以 174；双表更新每步取最慢卡再取中位数。单卡峰值为 PyTorch 已分配张量的最大值，不含 Host 表和主机动量。

| 方案 | 均步 ms | 双表更新 P50 ms | 单卡峰值 GB |
|---|---:|---:|---:|
| 双融合·卸载 Ascend C | 130.29 | 13.61 | 0.301 |
| 官方核·卸载 TileLang | 131.88 | 13.85 | 0.301 |
| 主仓·卸载 ActiveRowAdam，复跑 | 123.88 | 6.05 | 0.301 |

[窗口记录](validation/review-20261229-sparse/windows.json)中，主仓 Adam 首轮、Ascend C 复跑和旧版历史行补零均在计时中观察到同卡进程，只用其 loss，不能据此报告加速比。双融合比这次主仓复跑多 6.41 ms/步（5.17%）。轮询不能排除短时干扰。两个核的单次均步相差 1.59 ms，不据此断言性能排名。

#### 稀疏分段与全尺寸推算

**先看结论。** 缩比负载下，不建议只为 1,794 行改小归一化的分核粒度。五轮本地计算只有约 0.56 ms，六次跨卡求和及等待约 2.28 ms。放大到 7 万行以后，双融合省下的本地计算时间重新显现，但 CPU 读写权重和动量的时间已经远大于它。下一轮应该优先测主机取行、写回以及分片不均衡；保留两种负载做回归。

**从哪里得到行数？** 以本机 DeepSeek-V4.1-Flash-1017 的 40 层配置为准，层索引 1、14 各一张表，分别为 384,006,168、384,016,682 行，宽度均为 256。主仓 8 卡示例默认减到 10 层、仅保留第 1 层的表。这里借用它的 VP=8、每卡 1 条序列、长度 4,096、累积 1 步来估算 40 层双表的**行数**。本次没有运行 40 层整网训练。

表容量决定要存多少行，更新量取决于这批输入查到了多少个不同的行。每个位置分别取 2、3、4 阶短语，每阶 8 个头，共查 24 行。8 卡 × 4,096 个位置 × 24 = 每表 786,432 次查询，平均每卡 98,304 次（去重前，非每卡硬上限）。用真实分词器、压缩词表、哈希素数和 VP 连续分片布局，对 PTB 训练文本连续取 12 个不重叠窗口，每条序列独立开始，在每张表内按行号去重。统计的是查表行号，未执行反向、掩码丢弃或真实多模态数据处理，不等于生产训练的梯度行数保证。

| 每次更新的输入 | 单卡单表最少行 | 平均行 | 各表最忙分片的均值 | 最多行 |
|---|---:|---:|---:|---:|
| 8 × 512 | 7,888 | 9,870 | 11,217 | 11,453 |
| 8 × 4,096 | 51,147 | 71,299 | 85,949 | 86,933 |
| 16 × 4,096，扩大有效批量的敏感性分析 | 91,320 | 134,852 | 167,150 | 169,001 |

各阶、各头拥有不重叠的连续区间。短语重复较多的 2 阶与较少的 4 阶分到不同卡，所以各卡负载并不相同。8 × 4,096 时忙卡平均比全卡平均多 20.5%。再扩大批量，有分片会超过 131,072 行的暂存上限，转用普通临时内存；本次没有拿上限以内的耗时去线性外推这一路径。

**四卡单表回放。** CPU 上仍用每卡 3,000,320 行的主机分片，按各档行数构造分散且有序的索引和合成 W、M、G。每 128 行设一行零梯度，每 256 行再将对应动量设零，包含未过筛行。两后端使用相同输入、同一组四卡 0–3，每轮交换先后，恢复初始值；每种测法各预热 2 次。每次对 W、M 写回结果比摘要，过筛数独立复核。改变打包行数能模拟设备负载，但没有复现 4,800 万行物理分片的主机缓存行为和整网竞争。

下表单位 ms。**原调用**为 Fork `d4630ea` 的优化器 step，取 12 次每次最慢卡的均值。右侧是另 12 次分段回放，每次沿总耗时最长的那张卡拆开后求均值。CPU 先取 W，提交异步搬入和 FP8 转换，再取 M；“搬入”含提交、梯度转换和同步等待，已被取 M 掩盖的时间不重复计。“选值回传”含设备上选择原值或新值、回传 M 和 W。分段插入同步，分段合计与原调用不要求相等。

| 每卡行数 | 单表后端 | 原调用 | CPU 取行 | 搬入 | 设备调用 | 选值回传 | CPU 写表 | 分段合计 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1,794 | 官方核·卸载 TileLang | 5.62 | 0.57 | 0.91 | 3.05 | 0.22 | 0.71 | 5.46 |
| 1,794 | 双融合·卸载 Ascend C | 5.48 | 0.51 | 1.06 | 2.91 | 0.33 | 0.71 | 5.52 |
| 9,870 | 官方核·卸载 TileLang | 11.12 | 2.23 | 2.46 | 3.37 | 0.63 | 2.40 | 11.09 |
| 9,870 | 双融合·卸载 Ascend C | 11.27 | 2.25 | 2.66 | 3.27 | 0.69 | 2.27 | 11.14 |
| 71,299 | 官方核·卸载 TileLang | 43.40 | 14.64 | 7.95 | 3.72 | 2.60 | 14.90 | 43.82 |
| 71,299 | 双融合·卸载 Ascend C | 43.16 | 15.62 | 7.46 | 3.69 | 2.61 | 14.71 | 44.10 |
| 86,933 | 官方核·卸载 TileLang | 55.62 | 19.68 | 10.25 | 3.73 | 3.10 | 18.52 | 55.29 |
| 86,933 | 双融合·卸载 Ascend C | 55.27 | 20.41 | 10.00 | 3.32 | 3.16 | 18.50 | 55.39 |

**设备内部。** 独立 8 轮 NPU Event，每轮对所有卡取平均，单位 ms。准备和筛行不含求和通信，五轮本地归一化含卡内列归约及更新缩放系数。通信区间含流调度、卡间等待和发起集体操作的成本，不能当作链路传输时间，也不能再叠加到上表。事件会影响调度。

| 每卡行数 | 单表后端 | 准备和筛行 | 五轮本地归一化 | 最后归一化及写 W | 首次求和 | 5 次列求和 |
|---|---|---:|---:|---:|---:|---:|
| 1,794 | 官方核·卸载 TileLang | 0.340 | 0.553 | 0.052 | 0.477 | 1.800 |
| 1,794 | 双融合·卸载 Ascend C | 0.187 | 0.561 | 0.034 | 0.441 | 1.837 |
| 71,299 | 官方核·卸载 TileLang | 0.368 | 1.095 | 0.208 | 1.060 | 1.379 |
| 71,299 | 双融合·卸载 Ascend C | 0.229 | 0.576 | 0.082 | 0.912 | 1.986 |
| 86,933 | 官方核·卸载 TileLang | 0.413 | 1.306 | 0.255 | 1.019 | 1.556 |
| 86,933 | 双融合·卸载 Ascend C | 0.252 | 0.688 | 0.129 | 1.081 | 2.249 |

**优化空间怎么判断？** 1,794 行只能给 8 个 AIV 分到 256 行任务。71,299 行有 279 份任务，足够分给 64 个 AIV。此时三段本地耗时从 1.671 降至 0.887 ms，减少约 47%，但原调用只差约 0.24 ms，不能把单次回放的小差值解读为稳定加速。即使再将五轮本地耗时减半，按事件均值也只省约 0.29 ms；反之若 CPU 取行与写表都减少 20%，按分段均值可减少约 6.07 ms。两者均是敏感性估计，实际收益还受重叠和跨卡等待制约。

**负载不均衡。** 从 8 卡第一批第一张表取第 0、2、4、7 个分片的行数，在四卡上分别回放 52,638、60,227、75,393、85,708 行。Ascend C 原调用均值 47.78 ms，首次求和区间从均匀档的 0.91 ms 增至 3.99 ms；这时只求一个 FP32 数，快卡等慢卡的时间也落在这里。两个档位的总行数也有差异，不能把增量全部归因于负载不均。八卡等待期间未取得连续空闲窗口；这里是四卡代理实验，不推算八卡整步或 40 层模型的吞吐。

[当前主机适配](https://gitcode.com/pengshihao/FSDPTurbo/blob/d4630eabec7434388f270edb9190d823ee89ddee/fsdp_turbo/models/deepseek/deepseek_v41/engram/sinkhorn_optimizer.py) · [哈希统计](validation/review-20261229-phases/flashRows29.json) · [四卡回放记录](validation/review-20261229-phases/sparsePhases29.json) · [复核脚本](validation/verify_sparse_phases.py)

复现沿用下方四卡环境和当前 Fork。CPU 统计与回放使用不同进程；取得空闲四卡后再执行第二条命令。回放使用预先固定的各档行数，离线脚本核对其与哈希记录的对应关系。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python validation/count_flash_sparse_rows.py --checkpoint "$DS_CHECKPOINT" --ptb "$PTB_DATA" --output "$OUT/flashRows29.json"
torchrun --standalone --nproc-per-node=4 validation/benchmark_sparse_phases.py --output "$OUT/sparsePhases29.json"
python3 -B validation/verify_sparse_phases.py
```

#### 小表验证和复现

- [CPU 四进程](validation/review-20261229-sparse/cpuEdges.json)：4,097 行/分片，6 步 × 4 分片。全表参考把缺席行的 G 和临时 M 设零，只把当前行的 M 写回持久状态。24 次全表 W、M 逐位一致，覆盖单分片无梯度、重复梯度相抵、空稀疏张量、未过筛行和断点恢复。
- [CPU 固定输入小模型](validation/review-20261229-sparse/cpuLoss.json)：2,048 行、256 列、64 类的查表分类任务，180 步，稀疏打包与全表显式掩码逐步 loss 和梯度范数相同，执行时也核对最终 W、M。此例中旧版和新版的 loss 也相同，不能只用 loss 判断历史行是否被冻结。这个小模型不用于评价 PTB 训练质量。
- Fork `d4630ea` 的 5 项 CPU 单测通过，涵盖显式零、缺席、再命中、逻辑分母、暂存区上限和断点。首轮 Ascend C 的 JSON 记录的是提交前 HEAD 19ea76a，优化器源文件 SHA-256 与 d4630ea 一致。原始记录保留版本号和文件摘要供核查。

[训练驱动](validation/benchmark_fsdp_a5_trainer.py) · [逐步参考](validation/verify_host_sinkhorn_update.py) · [CPU 小模型](validation/verify_sparse_loss_cpu.py) · [离线复核](validation/verify_sparse_training.py) · [开发规范自检](validation/review-20261229-sparse/guide.md)

按下方[四卡环境](#复现四卡)准备依赖与 `run_ptb`，本轮 `FSDP_SRC` 用 d4630ea，`FSDP_BASE` 用独立检出的 19ea76a。按机器规则取得同一组四卡，使用新的输出目录。两次独立复跑沿用相同命令，另取文件名。

```bash
run_ptb --steps 180 --sinkhorn --output "$OUT/sparseAC.json"
run_ptb --steps 180 --sinkhorn --sinkhorn-backend tilelang --output "$OUT/sparseDS.json"
run_ptb --steps 180 --output "$OUT/sparseAdam.json"
PYTHONPATH="$FSDP_BASE:$PYTHONPATH" run_ptb --steps 180 --sinkhorn --output "$OUT/origHistory.json"
run_ptb --steps 180 --sinkhorn --shadow --output "$OUT/sparseShadow.json"
# CPU 环境：仅需当前 Fork，使用 Gloo
TORCH_DEVICE_BACKEND_AUTOLOAD=0 torchrun --standalone --nproc-per-node=4 validation/verify_host_sinkhorn_update.py --cpu --output "$OUT/cpuEdges.json"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 torchrun --standalone --nproc-per-node=1 validation/verify_sparse_loss_cpu.py --output "$OUT/cpuLoss.json"
# 对仓内归档重算，不加载 PyTorch
python3 -B validation/verify_sparse_training.py
```

### 历史对照：12 月 28 日的主机暂存优化

以下 36 步记录对比的是**都处理历史行**时的主机适配。下文“新版”限指当日的 19ea76a，不是当前的本步稀疏更新。复现这组实验的驱动和校验脚本请用本仓 `db1ef2c`。

**2026-12-28，六层双表，四卡 0–3。** 双融合·卸载的均步从 192.05 降到 **166.00 ms**，节省 26.05 ms（13.56%）；双表更新中位数从 72.34 降到 **45.94 ms**（36.49%）。同一套改动让官方核·卸载的均步也下降了 13.14%。新版双融合仍比主仓·卸载 ActiveRowAdam 多 41.14 ms/步。两种优化器的更新规则不同。

[训练驱动](validation/benchmark_fsdp_a5_trainer.py) · [旧版 d75ee1e](https://gitcode.com/pengshihao/FSDPTurbo/commit/d75ee1eb0259203bce6a4963014f7fbb54446ee9) · [新版 19ea76a](https://gitcode.com/pengshihao/FSDPTurbo/commit/19ea76a246da136b6854efac008d6d0d2ebfd9f6) · [计时窗口](validation/review-20261228-staging/windows.json) · [离线复核](validation/verify_host_training.py)

| 同一主仓训练器，卡 0–3 | 均步 ms | 双表更新 P50 / P95 ms | 张量峰值 / 分配器预留峰值 GB |
|---|---:|---:|---:|
| [主仓·卸载 ActiveRowAdam](validation/review-20261228-fork/arPacked4.json) | 124.86 | 5.48 / 6.99 | 0.301 / 0.508 |
| [官方核·卸载 TileLang，旧版适配](validation/review-20261228-fork/dsPacked4.json) | 193.77 | 70.90 / 105.38 | 0.301 / 1.063 |
| [官方核·卸载 TileLang，新版适配](validation/review-20261228-staging/dsV1.json) | 168.31 | 50.17 / 63.90 | 0.317 / 1.063 |
| [双融合·卸载 Ascend C，旧版适配](validation/review-20261228-fork/acPacked4.json) | 192.05 | 72.34 / 106.91 | 0.301 / 0.508 |
| [双融合·卸载 Ascend C，新版适配](validation/review-20261228-staging/fastV1.json) | 166.00 | 45.94 / 66.53 | 0.301 / 0.667 |

**测量口径。** 每卡每表 3,000,320 行，预热 6 步、连续计时 30 步。各组使用主仓训练器、相同 CPU 绑核、PTB 输入、检查点切片、初始表摘要、学习率调度、ElasticBuffer、全局梯度裁剪、FSDP/EP/VP=4 及主干 AdamW。均步取最慢卡的窗口除以 30，双表更新用优化器前后钩子记录墙钟，每步取最慢卡再统计分位数。显存为各卡 PyTorch 峰值的最大值，不是整卡占用。双融合已分配张量峰值相同，分配器预留峰值增加约 0.159 GB。

**跨轮比较。** 表中旧版和 Adam 取当天 15 时的同配置记录，新版取 17 时记录。后两组在预热前后观察到其他进程，表中各组的第 6 步结束至第 36 步结束之间均未采到同卡进程；轮询不能排除短时干扰。[旧版复跑](validation/review-20261228-staging/origV1.json)和 [Adam 复跑](validation/review-20261228-staging/adamV1.json)在计时中分别于 17:45:00、17:51:29 检测到同卡进程，332.07、130.58 ms 均不计入性能比较。一次窗口不足以判断两种设备核之间 2.31 ms 的整步差异是否稳定。

**改了什么。** 主仓 Adam 只更新当前有梯度的行。两种 Sinkhorn 后端都按相同行序处理本步和历史命中行的并集，复用主仓的裁剪后梯度，每表仍做六次 VP 求和。官方核指 DeepSeek 四类 TileLang 核加行范数、权重写回两个适配核；仅在实验进程中注册。两种后端在各自同版对照中共用以下流程：

| 环节 | 旧版适配 | 新版适配 |
|---|---|---|
| CPU 准备 | 逐步分配临时张量，取 W 转 FP8，取 M，填充整份打包 G | 复用两表共享的缓冲区，取 BF16 W 和 FP32 M；只发送当前梯度值及其位置 |
| NPU 更新 | 接收 FP8 W、FP32 M 和 BF16 G，调用对应后端 | 保留 BF16 W 原值，在卡上转 FP8、把当前梯度填进零初始化的 G，调用对应后端 |
| CPU 写回 | 取回 W、M 和掩码，CPU 选中过筛行后转换、写入 | NPU 为过筛行选更新值、其余行选 BF16 原值；W 和 M 回传完成后 CPU 按行写入 |

每个优化器最多保留 131,072 行 × 256 × 6 字节 = **192 MiB** 主机暂存区，超过上限使用普通临时内存，不丢弃历史行。上限不包含全表动量、临时张量及分配器保留的内存。训练记录中的 commit 是当时 HEAD d75ee1e，新版在未提交的工作区运行；随后提交 19ea76a 增加了缓存上限。四卡逐步核验中每卡每表最多 62,207 行，未触及该上限；超限路径另做 CPU 回归。

| 双表更新，逐步取最慢卡后求均值，ms | 第 7–16 步 | 第 17–26 步 | 第 27–36 步 |
|---|---:|---:|---:|
| 主仓·卸载 | 5.58 | 5.74 | 5.48 |
| 官方核·卸载，旧版适配 | 48.88 | 72.52 | 104.51 |
| 官方核·卸载，新版适配 | 34.76 | 50.13 | 61.37 |
| 双融合·卸载，旧版适配 | 46.48 | 71.70 | 97.52 |
| 双融合·卸载，新版适配 | 32.11 | 46.91 | 63.13 |

#### 12 月 28 日的逐步精度与裁剪

**同梯度校验。** [独立校验组](validation/review-20261228-staging/verifyV1.json)从主仓表优化器接收已经过全局裁剪的稀疏梯度，用旧 CPU 打包流程和官方核独立维护参考表与动量。36 步 × 4 卡 × 2 表 = **288 次**，每次核对历史行集合、这些行的 BF16 权重及 FP32 动量，逐位一致。此组额外执行参考更新，不用于计时。[单卡对全表](validation/review-20261228-staging/compare_host.json)还覆盖普通和锁页内存、空梯度、未过筛行及中途恢复。Fork 中五项 CPU 测试通过，包括不同大小表交替更新、超限分支、断点保存和继续训练。

**独立训练。** 下表比较 36 步日志，不是同梯度复算。主仓未启用确定性执行；两次训练的梯度不完全相同，不能用接近的 loss 代替逐位校验。阈值 1.0、全局裁剪位置和调度都未改。双融合新版 36 步中 34 步触发裁剪，末步 loss 为 7.420297。

| 双融合新版对照对象 | loss 平均绝对差 | loss 最大绝对差 | 梯度范数最大绝对差 | 对方触发裁剪步数 |
|---|---:|---:|---:|---:|
| 官方核·卸载，新版适配 | 0.000126 | 0.000373 | 0.027075 | 34 |
| 双融合·卸载，旧版适配复跑 | 0.000230 | 0.000836 | 0.145961 | 35 |
| 主仓·卸载 ActiveRowAdam 复跑 | 0.000143 | 0.000366 | 0.025333 | 34 |

Adam 与 SinkhornMomentum 是不同优化算法。36 步 loss 接近只说明这次短跑没有明显偏离，不能说明长期收敛或最终质量等价。

#### 固定输入：开销在哪里

以下为**优化前**的[分段回放](validation/benchmark_sinkhorn_offload_phases.py)和[原始数据](validation/review-20261228-fork/offloadphases4.json)，用于说明为何优先改 CPU 行处理。下表不代表新版耗时占比。

每卡单表合成输入，物理分片 3,000,320 行，全局逻辑行数 12,000,000。固定当前梯度 2,048 行，其中 1,024 行是新行；只改变打包总行数。两后端交替先后，每次还原相同 W、M、G 和行号；每档预热 2 次，每后端 8 次墙钟、另 8 次 NPU Event。每个分片逐次校验更新后的 FP8 W、FP32 M、掩码和 BF16 查表结果，摘要一致。各档均为全部打包行过筛，不等价于训练某一步的过筛率。单位 ms，按 4 卡 × 8 次取算术均值。

| 打包行数 | 方案 | CPU 整理及转换 | H2D | 设备调用含等待 | D2H | CPU 写回 | 单表总计 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10,000 | 官方核·卸载 | 5.057 | 2.154 | 3.549 | 1.803 | 3.893 | 16.458 |
| 10,000 | 双融合·卸载 | 5.091 | 2.078 | 3.591 | 1.790 | 3.847 | 16.397 |
| 39,689 | 官方核·卸载 | 15.640 | 5.248 | 3.502 | 3.724 | 15.009 | 43.123 |
| 39,689 | 双融合·卸载 | 15.414 | 5.277 | 3.453 | 3.514 | 15.010 | 42.667 |
| 62,207 | 官方核·卸载 | 23.770 | 5.231 | 3.770 | 5.275 | 22.902 | 60.947 |
| 62,207 | 双融合·卸载 | 24.235 | 5.237 | 3.569 | 5.236 | 23.091 | 61.370 |

双融合最后一档，CPU 整理 24.235 ms 包括构造行集合与填 G 4.779 ms、取 W 转 FP8 9.028 ms、取 M 10.428 ms；CPU 写回 23.091 ms 包括写 M 7.918 ms、筛行 0.368 ms、取出并转换过筛 W 后写表 14.806 ms。主机合计 47.33 ms，两向传输合计 10.47 ms。先检查 CPU 按行提取、转换和写回，比继续提高 AIV 并行度更有针对性。**77.1% 是单表合成回放中的 CPU 占比，不能套用为训练慢于 Adam 的归因百分比。**

| 62,207 行，独立 Event 轮次 | 准备及筛行 | 五轮本地归一化及缩放 | 6 次跨卡求和及等待 | 权重写回 |
|---|---:|---:|---:|---:|
| 官方核·卸载 | 0.375 | 0.879 | 2.620 | 0.194 |
| 双融合·卸载 | 0.202 | 0.595 | 2.790 | 0.090 |

Event 版对两条路径的实际设备核做分段调用，与原路径核对结果。通信间隔含等待其他卡和流调度；插入事件也有成本，不是纯链路时间，不能和上面的墙钟相加。训练的两张表不等同于两倍单表合成回放。

#### DeepSeek 的说法与公开实现

[原始 Engram 论文表 5 的优化器配置](https://arxiv.org/pdf/2601.07372#page=33)采用 Adam 更新 Engram 嵌入。[DeepSeek-V4.1-Flash §2.5 和算法 1](https://arxiv.org/pdf/2609.19969#page=15)才引入动量加 Sinkhorn 的方案，明确只需一个动量状态，并报告经验表现优于 Adam；这里没有给出相对 CPU ActiveRowAdam 的每步毫秒、吞吐或到达同一 loss 所需时间。报告的有效步长为调度学习率 × 0.18，Fork 当前直接用调度学习率。两组 Sinkhorn 均沿用 Fork 规则，本次不评价收敛。[§3.1.3](https://arxiv.org/pdf/2609.19969#page=18)还说明了 FP8 查表、跨副本分摊状态、预取及通信重叠；本次测的是主仓 BF16 Host 表的更新适配。

2026-12-28 核对 [DeepSeek TileKernels 的 Ascend 实现](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py)，远端 main 仍是 370fc7f，与固定版本一致。本次未找到更新的完整训练优化器。

#### 复现四卡

沿用[主仓 CANN 9.3.0 环境](#八卡完整模型启动验证)和 1017 检查点，补充 TileLang 0.1.16、ml-dtypes 0.5.1、NumPy 1.26.4。将 `FSDP_SRC` 指向新版 Fork 19ea76a，`FSDP_BASE` 指向旧版 d75ee1e，`TILEKERNELS_ROOT` 指向 TileKernels 370fc7f，`PTB_DATA` 和 `DS_CHECKPOINT` 指向语料与检查点，`OUT` 指向新的输出目录。按机器规则取得同一组四卡后依次运行。各次使用独立进程，`--shadow` 额外执行参考更新，不用于测速。

```bash
export PYTHONPATH="$FSDP_SRC:$TILEKERNELS_ROOT:$PYTHONPATH"
export TILELANG_DEFAULT_TARGET=ascend HCCL_ALGO='reducescatter:sole{mesh}'
run_ptb() {
    torchrun --standalone --nproc-per-node=4 validation/benchmark_fsdp_a5_trainer.py \
      --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" "$@"
}
run_ptb --sinkhorn --shadow --output "$OUT/verifyV1.json"
run_ptb --sinkhorn --output "$OUT/fastV1.json"
run_ptb --sinkhorn --sinkhorn-backend tilelang --output "$OUT/dsV1.json"
PYTHONPATH="$FSDP_BASE:$PYTHONPATH" run_ptb --sinkhorn --output "$OUT/acPacked4.json"
PYTHONPATH="$FSDP_BASE:$PYTHONPATH" run_ptb --sinkhorn --sinkhorn-backend tilelang --output "$OUT/dsPacked4.json"
PYTHONPATH="$FSDP_BASE:$PYTHONPATH" run_ptb --output "$OUT/arPacked4.json"
torchrun --standalone --nproc-per-node=4 validation/benchmark_sinkhorn_offload_phases.py \
  --output "$OUT/offloadphases4.json"
```

在同一环境另取一张卡，用 `torchrun --standalone --nproc-per-node=1 validation/verify_host_sinkhorn_update.py --output "$OUT/compare_host.json"` 做单卡全表对照。仓库根目录运行 `python3 -B validation/verify_host_training.py` 复核归档的四卡对照和精度记录；`python3 -B validation/verify_fsdp_offload_review.py` 重算旧版分段数据。两条离线命令均不使用 NPU。

### FSDPTurbo 主仓 A5 卸载基线

**12 月 26 日的训练器连通性验证。** 当时只跑主仓已有的 ElasticBuffer + ActiveRowAdam。128.23 ms 来自这个版本；12 月 28 日的[主机暂存对照](#历史对照12-月-28-日的主机暂存优化)使用另一轮的 124.86 ms。固定 [Ascend/FSDPTurbo 主仓 1151be9](https://gitcode.com/Ascend/FSDPTurbo/tree/1151be92ba7eaf894744f61f1206b36f93b927ba)，从 [config_A5.yaml](https://gitcode.com/Ascend/FSDPTurbo/blob/1151be92ba7eaf894744f61f1206b36f93b927ba/examples/deepseek_v41/config_A5.yaml) 读算子和优化器设置。主仓查表时按请求取行，反向把行梯度送给该分片的持有者，CPU 上的 Adam 只更新有稀疏梯度的行。它不需要把 W/M 行送去 NPU 做全表归一化。

**共同负载。** 单机四卡，六层文本主干，宽 256、4 个注意力头，两个接入点（索引 1、4），每卡每表 3,000,320 × 256，英文 PTB 每卡 4 条序列，每条 129 个输入位置、128 个预测目标。沿用种子 1541 和检查点 1、14 层的切片初始化。前 6 步预热，随后 30 步计时。均步取最慢卡窗口墙钟除以 30，P50/P95 先逐步取最慢卡；显存取四卡中最大的 PyTorch 已分配张量峰值，另列分配器预留峰值，均为十进制 GB。完整八卡多模态样例的数据、模型及并行规模与本试验不同。

**设备和主机分别记账。** 每卡主机持有两张锁页 BF16 表（共 3.072 GB）和四个 FP32 Adam 状态矩阵（共 12.289 GB），合计约 **15.36 GB**，不含进程本身、稀疏梯度和通信工作区。张量显存不包括所有 HCCL、运行时或 ElasticBuffer 原生分配，不能当成整卡 HBM。每个进程检查两张表的参数已变化、两个矩均在 CPU、优化器步号为 36、没有遗留梯度。各卡的 `audit` 记录实际调用的后端，以及两张表在训练模式下建立的 ElasticBuffer 容量。

**主仓训练器（四卡缩比，已跑通）。** [驱动](validation/benchmark_fsdp_a5_trainer.py)继承主仓 `DeepseekV41Trainer`，替换缩比模型参数和 PTB 输入，记录每步数据。模型包装、训练循环、裁剪、优化器和调度使用主仓实现。FSDP、EP、VP 都是 4，去掉视觉模块和采样分析。注意力、mHC、位置编码、路由和查表按实际调用核验。两张表在每个进程上均有更新，两个 Adam 状态保留在 CPU。以下两行都指定 `HCCL_ALGO='reducescatter:sole{mesh}'`，用于处理本机四卡默认 ReduceScatter 建链超时。第二行用于回看旧形状，不作为默认基线。

| 注意力配置（头宽 / 旋转维度 / 窗口） | 均步 ms | 每步 P50 / P95 ms | 已分配 / 预留峰值 GB | 30 步中触发裁剪 |
|---|---:|---:|---:|---:|
| [A5 默认算子，Ascend C，512 / 64 / 128](validation/review-20261226-fsdpturbo/a5trainer4.json) | 128.23 | 131.79 / 138.73 | 0.301 / 0.508 | 30 |
| [原小模型，eager，64 / 32 / 129](validation/review-20261226-fsdpturbo/a5trainer_original4.json) | 126.50 | 129.08 / 136.05 | 0.317 / 0.436 | 27 |

复现主仓四卡缩比时使用[主仓环境](#八卡完整模型启动验证)、PTB 数据和 1017 检查点，按机器规则取得四卡后运行 `torchrun --standalone --nproc-per-node=4 validation/benchmark_fsdp_a5_trainer.py --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --output "$OUT/a5trainer4.json"`，设置上面的 HCCL 算法。[第一阶段的自写循环](#自写循环的主干对照)不使用这个训练器。

### 八卡训练进度

**八卡 10 层单表：等待资源，未启动。** [驱动](validation/benchmark_fsdp_a5_8p.py)使用主仓 `config_8p_A5.json`，保留 384,006,168 行 × 256 的完整单表、32 个路由专家、默认图文输入管线；准备预热 2 步、计时 3 步。12 月 28 日卡池服务不可达，等待 25 分钟未获得全空闲的 8 卡，未启动训练，也没有八卡耗时或显存数据。下节的 40 层 OOM 属于另一套配置。

#### 八卡完整模型启动验证

**2026-12-26，DeepSeek-V4.1-Flash-1017，0 / 5 步。** 直接运行 [Ascend/FSDPTurbo 1151be9 的 train.py](https://gitcode.com/Ascend/FSDPTurbo/blob/1151be92ba7eaf894744f61f1206b36f93b927ba/examples/deepseek_v41/train.py)。八个进程已启动，日志确认主干分片（FSDP）、专家并行（EP）、词表并行（VP）都是 8。主仓在 `trainer.setup → build_model → initialize_deepseek_v41_model → _materialize_parameters` 给本卡权重分配显存时失败。rank 0 运行时报告容量 91.75 GiB、已分配 89.98 GiB、预留 90.03 GiB、剩余 984.41 MiB，下一块需要 2.11 GiB。七个进程明确报出相同的显存错误，任务退出码 1。**没有进入前向、反向、优化器创建或更新，不能报告训练步时间或稳态峰值。**

[启动配置差异与命令](validation/review-20261226-fsdpturbo/full8_launch.json) · [日志节选（路径缩写）](validation/review-20261226-fsdpturbo/full8_excerpt.txt) · [容量核算结果](validation/review-20261226-fsdpturbo/full8_capacity.json) · [离线核算脚本](validation/check_fsdp_a5_full.py)

**模型和权重。** 本机另有 DeepSeek-V4-Flash-0731，它的配置没有这两张 Engram 表。本次选 V4.1-Flash-1017，索引列出的 48 个权重分片均存在，两个表头记录的格式为 FP8 E4M3。主仓 [完整训练配置](https://gitcode.com/Ascend/FSDPTurbo/blob/1151be92ba7eaf894744f61f1206b36f93b927ba/examples/deepseek_v41/model_config/config_full_bf16.json) 使用 40 层语言主干、32 层视觉塔、索引 1 和 14 两张表，按训练入口要求关闭 MTP/DSpark。默认八卡示例 `config_8p_A5.json` 只有 10 层、单表。本次使用本机分词器，沿用主仓随机初始化路径；未加载 FP8/FP4 推理权重，主仓训练入口要求 BF16。下表均按 1 GiB = 1,073,741,824 字节。

| 目标方案 | 验证状态 | 与该方案有关的独立容量下限 |
|---|---|---|
| 主仓·卸载（ElasticBuffer + ActiveRowAdam） | 八卡实跑，主干初始化失败 | 仅路由专家权重 126.56 GiB/卡 |
| 官方核·不卸载（DeepSeek TileLang） | 未运行，受同一主干限制 | 仅两表 W + M 另需 114.44 GiB/卡 |
| 官方核·卸载（DeepSeek TileLang） | 未运行，受同一主干限制 | 主干的 126.56 GiB/卡仍需保留 |
| 双融合·不卸载 | 未运行，受同一主干限制 | 仅两表 W + M 另需 114.44 GiB/卡 |
| 双融合·卸载 | 未运行，受同一主干限制 | 主干的 126.56 GiB/卡仍需保留 |

**为什么把表卸载也不够？** 主仓默认把 Engram 表和它的两个 Adam 状态放在主机上，主干权重仍在卡上。每层有 384 个路由专家，每个词只选 6 个参与计算，但下一个词可能选到其余专家，所以八卡分片后每卡仍要存 48 个专家。每个专家包含三个 5,120 × 2,304 的矩阵。40 × 48 × 3 × 5,120 × 2,304 × 2 字节 = 126.56 GiB，已超过每卡物理容量 96 GiB。此处还没算注意力、主干梯度、主干优化器和激活。缩短序列或少跑几步无法减掉这些常驻权重。

**为什么不卸载还多一道限制？** 两表实际为 384,006,168 和 384,016,682 行，主仓将各表行数向上对齐到 2,048 的倍数。八卡切分后每卡分别是 48,001,024 和 48,002,304 行。两表合计行数 × 256 ×（1 字节 FP8 W + 4 字节 FP32 M）= 114.44 GiB/卡，未计 G 或临时矩阵。主仓卸载方案则需要全机 366.22 GiB 的 BF16 表，加上两份 FP32 Adam 状态合计 1,831.12 GiB 主机内存。这是容量计算，本次尚未分配 Adam 状态。

**复核。** 本组和上方主仓四卡验证使用隔离的 CANN 9.3.0、Python 3.12.16、PyTorch 2.10.0、torch_npu 2.10.0.post7、Transformers 5.22.2、triton-ascend 3.6.0.post3、cann-ops-transformer 1.0.0、MindSpeed-Ops 5e9ab7c。将 `FSDP_SRC` 指向 1151be9，`DS_CHECKPOINT` 指向 1017 目录。仅核算容量不占卡：

```bash
python validation/check_fsdp_a5_full.py --source "$FSDP_SRC" --checkpoint "$DS_CHECKPOINT" --hbm-gib 96
```

启动时使用主仓的 `generate_mock_data_for_vlmodel.py` 生成 64 条样本，每条两张 512 × 512 图、目标文本长度 4096，保留主仓批大小 1、最大序列长度 4096。对照上方启动记录替换 `config_A5.yaml` 的六个路径，采用 `run.sh` 的 CPU 亲和性、HCCL 端口和任务队列设置。未设置额外 HCCL 算法，未改变算子选择、精度、重计算、主干卸载、并行或全局裁剪。启动前确认卡池不可达且服务未启用，等八卡持续空闲后再次检查，运行中未观察到同卡其他进程，退出后确认已释放。
