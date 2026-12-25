# 三种方案：实测与复现

2026-12-25，单机 Ascend 950DT。[逐步看双列图](SINKHORN_FUSED_IMPLEMENTATION.md) · [原始记录](validation/review-20261225) · [离线校验](validation/verify_sinkhorn_review.py)

| 比较项 | A 官方核·不卸载 | B 双融合·不卸载 | C 双融合·卸载 |
|---|---|---|---|
| W/M 跨步位置 | NPU 显存 | NPU 显存 | 主机内存 |
| 前向 | NPU 取 FP8 行转 BF16 | NPU 取 FP8 行转 BF16 | CPU 取 BF16 查表副本 |
| 持有者合并梯度 | NPU 按行累加 FP32 | NPU 按行累加 FP32 | CPU 按行累加 FP32 |
| 更新输入 | FP8 W、FP32 M、BF16 G | FP8 W、FP32 M、BF16 G | FP8 W、FP32 M、BF16 G |
| 设备更新 | DeepSeek 四类原核＋两个 TileLang 适配核 | 融合准备、重建方向、融合写回 | 融合准备、重建方向、融合写回 |
| 五轮中每核怎样读矩阵 | 每次读 1 行 A | 每次读 16 行 G 和新 M | 每次读 16 行 G 和新 M |
| 筛行和列统计 | 1 次标量＋5 次向量求和 | 1 次标量＋5 次向量求和 | 1 次标量＋5 次向量求和 |
| 写回规则 | FP32 减法、限幅、单位尺度 FP8 | FP32 减法、限幅、单位尺度 FP8 | FP32 减法、限幅、单位尺度 FP8 |
| 整片 W/M 往返 | 无 | 无 | 单槽跨步流水，计入排空 |

A 的外部适配与 B/C 共用门槛、掩码、行列缩放初始化、通信与零列保护；A 的独立行范数核和权重更新核对齐融合版本的运算顺序。B/C 各有两种后端，**三种方案，五个运行组合**。A → B 固定放置和训练路径，B → C 固定实现后端。不能把 B → C 的全部变化都算成传输开销。

## 单表扩卡与峰值

[单卡](validation/review-20261225/operator1.json) · [双卡](validation/review-20261225/operator2.json) · [四卡](validation/review-20261225/operator4.json) · [测试代码](validation/benchmark_sinkhorn_backends.py)

每个卡数都单独用 torchrun 启动对应数量的进程，每进程一张卡。每个输入、每个实现预热 5 次，计时 30 次；按三个实现循环轮换起跑位置。每次从相同 W/M/G 重放，初态复制和同步在计时外。对每个样本取最慢卡，再算中位数 P50 和升序第 29 项 P95。设备时间来自同一流的 NPU Event，包含真实跨卡归约。墙钟含调用与末尾同步。峰值另做无重放缓存、无 profiler 的单次测量，取各卡最大值。显存按十进制 GB。

**四卡满尺寸稠密输入，单表、每卡 3,000,320 行 × 256。** 这里不含模型和主机搬运，C 与相同后端的 B 执行相同更新，在整步表里测 C。

| 方案 | 实现 | 准备 P50 ms | 五轮 P50 ms | 写回 P50 ms | 设备全段 P50 / P95 ms | 同步墙钟 P50 ms | 单卡张量峰值 GB |
|---|---|---:|---:|---:|---:|---:|---:|
| 官方核·不卸载 | TileLang | 4.53 | 32.02 | 8.42 | 44.96 / 45.11 | 45.17 | 11.537 |
| 双融合·不卸载 | TileLang | 2.90 | 26.99 | 2.75 | 32.64 / 32.78 | 32.89 | 5.421 |
| 双融合·不卸载 | Ascend C | 3.00 | 22.62 | 2.99 | 28.60 / 28.69 | 28.82 | 5.421 |

同为 TileLang，A → B 设备全段 P50 少 **12.32 ms（27.4%）**，每卡少 **6.12 GB**。准备、五轮和写回都更快。五轮虽要重建 A，但每次各读 16 行 G 和新 M，减少了搬运指令和同步次数。两个双融合后端都按 256 行分工、四级缓冲、每行调用一次向量函数。各段 P50 不能直接相加。

### 命中行、非零梯度行和过筛行

前向读过叫命中，多个贡献相抵后未必有非零梯度。合成实验直接控制非零梯度，不模拟哈希命中。即使本步 G 为零，候选方向仍有 0.9025 × 旧 M，所以有历史动量的行也可能过筛。按 750,080 行为一块，固定种子 1541 重复同一块；其中 450 行约 0.06%，56,256 行约 7.5%。前 256 个活跃行使用单位阵方向，保证确有 FP8 变化。

| 每卡非零 G / 过筛 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|
| 0.06% / 0.06% | 44.98 | 32.64 | 28.60 |
| 0.06% / 7.5% | 44.99 | 32.63 | 28.60 |
| 0.06% / 90% | 44.99 | 32.64 | 28.60 |
| 90% / 90% | 44.99 | 32.63 | 28.60 |
| 100% / 100% | 44.96 | 32.64 | 28.60 |

四卡、固定每卡行数，设备全段 P50，ms。三者都扫描整个分片，过筛比例变化对这段时间影响小。**不能由此推断卸载训练也不受影响**：CPU 需要按过筛行刷新 BF16 查表副本；本轮五档只覆盖设备计算。

### 固定整表和固定每卡是两个问题

同一档 0.06% 非零 G、7.5% 过筛。各列是设备全段 P50，ms。1 卡一行是两条曲线的共同起点。

| 固定量 | 卡数 | 每卡行数 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|---:|---:|
| 共同起点 | 1 | 3,000,320 | 44.72 | 32.54 | 28.48 |
| 整表 | 2 | 1,500,160 | 22.80 | 16.46 | 14.43 |
| 整表 | 4 | 750,080 | 11.51 | 8.40 | 7.39 |
| 每卡 | 2 | 3,000,320 | 45.11 | 32.62 | 28.59 |
| 每卡 | 4 | 3,000,320 | 44.99 | 32.63 | 28.60 |

固定整表时，B 的 TileLang 设备段从单卡 32.54 ms 到四卡 8.40 ms，加速约 3.87 倍。固定每卡时，四卡合计处理四倍的行。不同卡数使用的物理设备见各文件 `cards`；均为单机，不外推到跨机或整网。

## 双表整步

[单卡](validation/review-20261225/ptb1.json) · [双卡](validation/review-20261225/ptb2.json) · [四卡](validation/review-20261225/ptb4.json) · [训练驱动](validation/benchmark_sinkhorn_overlap.py)

六层主干、宽 256，T1/T4 分别用原检查点索引 1/14 的切片初始化。每卡每表 3,000,320 行，每卡每步 4 × 128 个 PTB 预测目标。每个组合独立重建相同初态，默认步长 0.00018，每组 36 步，去掉前 6 步，随后连续计时 30 步，末尾等待回传和刷新全部完成。**均步 = 各卡窗口墙钟最大值 ÷ 30**。它与单步 P50 的口径不同。主对照在 1 卡依次 A、B TileLang、B Ascend C、C TileLang、C Ascend C，2/4 卡从末尾往前跑；每组一个窗口，未穷举顺序。

| 方案 | 后端 | 单卡均步 ms | 双卡均步 ms | 四卡均步 ms | 四卡单步 P50 / P95 ms | 四卡单卡张量峰值 GB |
|---|---|---:|---:|---:|---:|---:|
| 官方核·不卸载 | TileLang | 803.74 | 812.54 | 798.95 | 797.52 / 803.08 | 17.122 |
| 双融合·不卸载 | TileLang | 770.25 | 784.86 | 774.77 | 771.57 / 787.03 | 11.266 |
| 双融合·不卸载 | Ascend C | 757.35 | 774.72 | 769.55 | 767.63 / 778.75 | 11.266 |
| 双融合·卸载 | TileLang | 913.58 | 937.17 | 979.57 | 963.20 / 1005.52 | 7.427 |
| 双融合·卸载 | Ascend C | 912.40 | 930.11 | 963.80 | 959.71 / 972.51 | 7.427 |

- 四卡 TileLang，A → B：每步少 **24.17 ms（3.03%）**，每卡少 5.86 GB。
- 四卡 TileLang，B → C：每步多 **204.79 ms（26.4%）**，每卡再少 3.84 GB。C 每卡每步往返约 15.36 GB 的 W/M。[跨步流水](SINKHORN_OVERLAP.md)
- 四卡 Ascend C，B → C：每步多 **194.25 ms（25.2%）**，每卡再少 3.84 GB。A 只用 TileLang。

### 单表省下的时间，怎样对应到整步？

四卡，先比较同为 TileLang 的前两列，再看 B 的 Ascend C 实现。两张表**依次更新**，因此时间可以粗略按两次估计，但两张表能复用临时空间，峰值不能乘二。全文先用原始数据计算差值和比例，再四舍五入；直接用表中数字相减可能差 0.01 ms。

| 计时范围 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|
| 稠密单表更新，设备 P50 | 44.96 ms | 32.64 ms | 28.60 ms |
| 训练中梯度就绪至更新结束，墙钟 P50 | 92.19 ms | 67.63 ms | 59.57 ms |
| 六层双表完整训练步，窗口均值 | 798.95 ms | 774.77 ms | 769.55 ms |

同为 TileLang，单表省 12.32 ms，两次粗估省 24.63 ms。训练里从梯度就绪到更新结束，实测少 24.56 ms，这段还包括主干 AdamW。整步均值少 24.17 ms，包含前向、反向、梯度归并等。三种口径的输入、计时边界和统计方法不同。主表中每个组合各取一个完整窗口，不能把这些差额精确分摊给单个核。

四卡整步首次运行期间观察到同卡任务，完整保留在[历史记录](HISTORY.md)。整步主表统一取随后第一组未观察到同卡任务、五个组合均完成的复测。两轮的逐步 loss 和末步状态摘要一致。单表另行计时。

## 正确性与 MindStudio

- 每组计时前另做全量对照。四卡满尺寸每档 3,072,327,680 个权重字节，B 两种后端相对 A 的权重字节差、动量数值差和掩码差均为 0，并检查实际权重变化、非有限值和预期过筛行数。按卡数分别比较，未假设跨卡数逐位相同。
- 六层训练在同卡数、同批次中，五次运行逐步全局平均 loss 和末步主干、各表 W/M/掩码的全量字节摘要一致。排空后，C 的两张 BF16 查表副本逐元素等于 FP8 权重的解码值。[两档步长、边界和独立加载测试](SINKHORN_PRECISION.md)。
- [下载四卡 rank 0 的 MindStudio 包](validation/review-20261225/mindstudio.zip)。三个目录分别有 `ascend_pytorch_profiler_0.db` 和 `kernel_details.csv`。打开 Stream 61，`official` 看任务 72964/72965（动量、行长度）、73060/73061（finalize、更新 W）；`tilelang` 看 73093/73188（融合准备、融合写回）；`ascendc` 看 73220/73315（Phase0、Phase2），中间搜索 `balanceRows`、`reduceColumns`。注意：三个 CSV 各有 7 条 `hcom_allReduce`。动量核前的一条是测试驱动的 `dist.barrier()`，表更新内是筛行 1 次、列平方和 5 次。采样独立于计时，每份采样的解析器均提示有 4 条不完整内存记录，峰值取框架单独测量。库通过 SQLite 完整性检查。

## 复现环境与命令

单机 Ascend 950DT，CANN 9.2.1，PyTorch 2.10.0、torch_npu 2.10.0.post7、TileLang 0.1.16，[TileKernels 370fc7f](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18)、[FSDPTurbo 9b22bb4](https://gitcode.com/sparse/FSDPTurbo/tree/9b22bb4e929ba85b53a7713181630e83a61058fa)。每进程绑 4 个 CPU 核。主机共享。四卡整步复测与双卡任务有时间重叠，使用不同 NPU 和不同的 CPU 亲和范围。每个卡数组内的五个组合依次运行。单卡对本地分片初始化做了适配。使用英文 PTB 和 DeepSeek-V4.1-Flash-1017 的两张表切片；初始化及输入摘要见 JSON。未执行真实全局裁剪、微批累积、溢出跳步和断点恢复。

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
