# 三种方案：实测与复现

2026-12-24，单机 Ascend 950DT。[逐步看双列图](SINKHORN_FUSED_IMPLEMENTATION.md) · [原始记录](validation/review-20261224) · [离线校验](validation/verify_sinkhorn_review.py)

| 比较项 | A 官方核·不卸载 | B 双融合·不卸载 | C 双融合·卸载 |
|---|---|---|---|
| W/M 跨步位置 | NPU 显存 | NPU 显存 | 主机内存 |
| 前向 | NPU 取 FP8 行转 BF16 | NPU 取 FP8 行转 BF16 | CPU 取 BF16 查表副本 |
| 持有者合并梯度 | NPU 按行累加 FP32 | NPU 按行累加 FP32 | CPU 按行累加 FP32 |
| 更新输入 | FP8 W、FP32 M、BF16 G | FP8 W、FP32 M、BF16 G | FP8 W、FP32 M、BF16 G |
| 设备更新 | DeepSeek 四类原核＋两个 TileLang 适配核 | 融合准备、重建方向、融合写回 | 融合准备、重建方向、融合写回 |
| 筛行和列统计 | 1 次标量＋5 次向量求和 | 1 次标量＋5 次向量求和 | 1 次标量＋5 次向量求和 |
| 写回规则 | FP32 减法、限幅、单位尺度 FP8 | FP32 减法、限幅、单位尺度 FP8 | FP32 减法、限幅、单位尺度 FP8 |
| 整片 W/M 往返 | 无 | 无 | 单槽跨步流水，计入排空 |

A 的外部适配与 B/C 共用门槛、掩码、行列缩放初始化、通信与零列保护；A 的独立行范数核和权重更新核对齐融合版本的运算顺序。B/C 各有两种后端，**三种方案，五个运行组合**。A → B 固定放置和训练路径，B → C 固定实现后端。不能把 B → C 的全部变化都算成传输开销。

## 单表扩卡与峰值

[单卡](validation/review-20261224/operator1.json) · [双卡](validation/review-20261224/operator2.json) · [四卡](validation/review-20261224/operator4.json) · [测试代码](validation/benchmark_sinkhorn_backends.py)

每个卡数都单独用 torchrun 启动对应数量的进程，每进程一张卡。每个输入、每个实现预热 5 次，计时 30 次；按三个实现循环轮换起跑位置。每次从相同 W/M/G 重放，初态复制和同步在计时外。对每个样本取最慢卡，再算中位数 P50 和升序第 29 项 P95。设备时间来自同一流的 NPU Event，包含真实跨卡归约。墙钟含调用与末尾同步。峰值另做无重放缓存、无 profiler 的单次测量，取各卡最大值。显存按十进制 GB。

**四卡满尺寸稠密输入，单表、每卡 3,000,320 行 × 256。** 这里不含模型和主机搬运，C 与相同后端的 B 执行相同更新，在整步表里测 C。

| 方案 | 实现 | 准备 P50 ms | 五轮 P50 ms | 写回 P50 ms | 设备全段 P50 / P95 ms | 同步墙钟 P50 ms | 单卡张量峰值 GB |
|---|---|---:|---:|---:|---:|---:|---:|
| 官方核·不卸载 | TileLang | 4.56 | 32.39 | 8.43 | 45.38 / 45.51 | 45.62 | 11.537 |
| 双融合·不卸载 | TileLang | 2.90 | 33.47 | 2.75 | 39.13 / 39.33 | 39.40 | 5.421 |
| 双融合·不卸载 | Ascend C | 3.01 | 32.68 | 2.99 | 38.68 / 38.89 | 38.94 | 5.421 |

同为 TileLang，A → B 设备全段 P50 降 **13.8%**，每卡少 **6.12 GB**。准备和写回节约的时间超过重建 A 的成本。各段分位数不能直接相加。两种双融合后端按相同的 256 行调度批次、逐行搬入 G/M、四级缓冲对照。Ascend C 的设备全段比 TileLang 短约 1.2%，不代表换语言就有固定收益。

### 命中行、非零梯度行和过筛行

前向读过叫命中，多个贡献相抵后未必有非零梯度。合成实验直接控制非零梯度，不模拟哈希命中。即使本步 G 为零，候选方向仍有 0.9025 × 旧 M，所以有历史动量的行也可能过筛。按 750,080 行为一块，固定种子 1541 重复同一块；其中 450 行约 0.06%，56,256 行约 7.5%。前 256 个活跃行使用单位阵方向，保证确有 FP8 变化。

| 每卡非零 G / 过筛 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|
| 0.06% / 0.06% | 45.37 | 39.13 | 38.69 |
| 0.06% / 7.5% | 45.38 | 39.14 | 38.69 |
| 0.06% / 90% | 45.38 | 39.14 | 38.68 |
| 90% / 90% | 45.39 | 39.14 | 38.67 |
| 100% / 100% | 45.38 | 39.13 | 38.68 |

四卡、固定每卡行数，设备全段 P50，ms。三者都扫描整个分片，过筛比例变化对这段时间影响小。**不能由此推断卸载训练也不受影响**：CPU 需要按过筛行刷新 BF16 查表副本；本轮五档只覆盖设备计算。

### 固定整表和固定每卡是两个问题

同一档 0.06% 非零 G、7.5% 过筛。各列是设备全段 P50，ms。1 卡一行是两条曲线的共同起点。

| 固定量 | 卡数 | 每卡行数 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|---:|---:|
| 共同起点 | 1 | 3,000,320 | 44.65 | 38.97 | 38.36 |
| 整表 | 2 | 1,500,160 | 22.60 | 19.72 | 19.40 |
| 整表 | 4 | 750,080 | 11.63 | 10.05 | 9.93 |
| 每卡 | 2 | 3,000,320 | 44.65 | 39.03 | 38.43 |
| 每卡 | 4 | 3,000,320 | 45.38 | 39.14 | 38.69 |

固定整表时 B 的 TileLang 设备段加速约 3.88 倍。固定每卡时，四卡合计处理四倍的行，耗时接近单卡。不同卡数使用的物理设备并不完全相同，见各文件 `cards`；均为单机，不外推到跨机或整网。

## 双表整步

[单卡](validation/review-20261224/ptb1.json) · [双卡](validation/review-20261224/ptb2.json) · [四卡](validation/review-20261224/ptb4.json) · [训练驱动](validation/benchmark_sinkhorn_overlap.py)

六层主干、宽 256，T1/T4 分别用原检查点索引 1/14 的切片初始化。每卡每表 3,000,320 行，每卡每步 4 × 128 个 PTB 预测目标。每个组合独立重建相同初态，默认步长 0.00018，每组 36 步，去掉前 6 步，随后连续计时 30 步，末尾等待回传和刷新全部完成。**均步 = 各卡窗口墙钟最大值 ÷ 30**。它与单步 P50 的口径不同。主对照在 1 卡依次 A、B TileLang、B Ascend C、C TileLang、C Ascend C，2/4 卡从末尾往前跑；每组一个窗口，未穷举顺序。

| 方案 | 后端 | 单卡均步 ms | 双卡均步 ms | 四卡均步 ms | 四卡单步 P50 / P95 ms | 四卡单卡张量峰值 GB |
|---|---|---:|---:|---:|---:|---:|
| 官方核·不卸载 | TileLang | 782.19 | 800.03 | 805.12 | 803.36 / 815.28 | 17.122 |
| 双融合·不卸载 | TileLang | 766.05 | 789.83 | 793.09 | 790.35 / 797.97 | 11.266 |
| 双融合·不卸载 | Ascend C | 765.50 | 787.11 | 792.16 | 789.71 / 801.00 | 11.266 |
| 双融合·卸载 | TileLang | 907.92 | 944.08 | 983.23 | 977.28 / 987.94 | 7.427 |
| 双融合·卸载 | Ascend C | 908.16 | 944.23 | 984.75 | 978.77 / 991.43 | 7.427 |

- 四卡 TileLang，A → B：每步少 12.03 ms（1.49%），每卡少 5.86 GB。单表的 13.8% 是算子收益，不能当整步收益；两张表顺序更新，临时空间可复用。
- 四卡 TileLang，B → C：每步多 190.14 ms（24.0%），每卡少 3.84 GB。A、B 均不搬 W/M；C 每卡每步仍往返约 15.36 GB。[看跨步流水怎样排](SINKHORN_OVERLAP.md)
- B 两后端四卡均步相差 0.93 ms，C 相差 1.52 ms 且快慢顺序相反。单窗口不能据此选出稳定赢家。每卡行数与每卡输入都固定，卡数增加时整表和全局批量也变大；横向不能算固定模型的加速比。

## 单独看访存安排

只改 G、新 M 每次搬入的行数，见[双融合的六档搬运对照](SINKHORN_FUSED_IMPLEMENTATION.md#一次搬-16-行是-16-行一起算吗)。两种后端共同选 16 行、四级缓冲、每行调用一次向量函数。下表是之前同时改变三项安排的实验，两组数据单独解读。

**仅改变 Ascend C 中间五轮的搬运和缓冲组织**：仍每 256 行分配给一个核、行顺序和公式不变，把逐行搬入、四级缓冲改成每次搬入 16 行、双缓冲；在一个向量函数中处理一块，减少逐行搬运、同步和列累加器的片上存取。准备和写回仍每块 16 行。保留原 TileLang 作同场参照。

| 四卡 | 主对照：逐行、四级缓冲 | 访存对照：16 行、双缓冲 |
|---|---:|---:|
| 双融合·不卸载 Ascend C，单表五轮 P50 | 32.68 ms | 12.06 ms |
| 双融合·不卸载 Ascend C，单表全段 P50 | 38.68 ms | 18.05 ms |
| 双融合·不卸载 TileLang，单表全段 P50 | 39.13 ms | 39.14 ms |
| 官方核·不卸载 TileLang，六层均步 | 805.12 ms | 805.32 ms |
| 双融合·不卸载 TileLang，六层均步 | 793.09 ms | 791.03 ms |
| 双融合·不卸载 Ascend C，六层均步 | 792.16 ms | 749.19 ms |
| 双融合·卸载 TileLang，六层均步 | 983.23 ms | 984.33 ms |
| 双融合·卸载 Ascend C，六层均步 | 984.75 ms | 941.54 ms |

两列各自独立重跑，PTB 的启动顺序也相反。大幅变化集中在 Ascend C 的五轮，不能归为“Ascend C 天生比 TileLang 快一倍”，也未拆分每块行数、缓冲级数和寄存器复用各自的份额。单表：[1 卡](validation/review-20261224/block_operator1.json) · [2 卡](validation/review-20261224/block_operator2.json) · [4 卡](validation/review-20261224/block_operator4.json)。整步：[1 卡](validation/review-20261224/block_ptb1.json) · [2 卡](validation/review-20261224/block_ptb2.json) · [4 卡](validation/review-20261224/block_ptb4.json)。

## 正确性与 MindStudio

- 每组计时前另做全量对照。四卡满尺寸每档 3,072,327,680 个权重字节，B 两种后端相对 A 的权重字节差、动量数值差和掩码差均为 0，并检查实际权重变化、非有限值和预期过筛行数。按卡数分别比较，未假设跨卡数逐位相同。
- 六层训练在同卡数、同批次中，五次运行逐步全局平均 loss 和末步主干、各表 W/M/掩码的全量字节摘要一致。排空后，C 的两张 BF16 查表副本逐元素等于 FP8 权重的解码值。[两档步长、边界和独立加载测试](SINKHORN_PRECISION.md)。
- [下载四卡 rank 0 的 MindStudio 包](validation/review-20261224/mindstudio.zip)。三个目录分别有 `ascend_pytorch_profiler_0.db` 和 `kernel_details.csv`。打开 Stream 61，`official` 看任务 72955/72956（动量、行长度）、73051/73052（finalize、更新 W）；`tilelang` 看 73084/73179（融合准备、融合写回）；`ascendc` 看 73211/73306（Phase0、Phase2），中间搜索 `balanceRows`、`reduceColumns`。采样独立于计时，解析器提示跨采样窗口有 4 条不完整内存记录，峰值取框架单独测量。库通过 SQLite 完整性检查。

## 复现环境与命令

单机 Ascend 950DT，CANN 9.2.1，PyTorch 2.10.0、torch_npu 2.10.0.post7、TileLang 0.1.16，[TileKernels 370fc7f](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18)、[FSDPTurbo 9b22bb4](https://gitcode.com/sparse/FSDPTurbo/tree/9b22bb4e929ba85b53a7713181630e83a61058fa)。每进程绑 4 个 CPU 核。主机共享，部分不同卡组的测试时间重叠。单卡对本地分片初始化做了适配。使用英文 PTB 和 DeepSeek-V4.1-Flash-1017 的两张表切片；初始化及输入摘要见 JSON。未执行真实全局裁剪、微批累积、溢出跳步和断点恢复。

先激活隔离环境，设置 `PYTHONPATH` 指向以上两个固定源码版本，`PTB_DATA` 和 `DS_CHECKPOINT` 指向语料和检查点，`OUT` 指向新的输出目录。核编译不需要占卡。

```bash
export TILELANG_DEFAULT_TARGET=ascend OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python validation/sinkhorn_ascendc.py "$OUT/row.so" --balance-rows 1
python validation/sinkhorn_ascendc.py "$OUT/block.so" --balance-rows 16
export ENGRAM_ASCENDC_LIB="$OUT/row.so"
```

按机器规则取得相应设备后运行。若有卡池，先检查 `npu-run status`，通过 `npu-run submit` 或有效租约内的 `npu-run run` 启动下列负载。P 分别取 1、2、4，卡数与进程数一致。下例为四卡主对照；主对照单卡去掉 `--reverse`，访存对照换用 block.so、输出改名并反过来选择该标志。`--profile` 只用于另采时间线。每条命令用新输出路径。手写版可在没有 TileKernels 的环境独立运行：只保留 FSDPTurbo 的源码路径，在最后一条命令追加 `--ascendc-only` 并选择单卡。

```bash
P=4
torchrun --standalone --nproc-per-node="$P" validation/benchmark_sinkhorn_granularity.py \
  --output "$OUT/granularity$P.json"
torchrun --standalone --nproc-per-node="$P" validation/benchmark_sinkhorn_backends.py \
  --output "$OUT/operator$P.json" --profile "$OUT/traces"
torchrun --standalone --nproc-per-node="$P" validation/benchmark_sinkhorn_overlap.py \
  --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --check-changes --reverse --output "$OUT/ptb$P.json"
torchrun --standalone --nproc-per-node="$P" validation/check_sinkhorn_backends.py --output "$OUT/edge$P.json"
torchrun --standalone --nproc-per-node="$P" validation/benchmark_sinkhorn_overlap.py \
  --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --live --steps 5 --warmup 1 --output "$OUT/live$P.json"
```

测试时 `npu-run status` 与 `pool` 均不可达，系统的 npu-pool 服务 inactive/disabled。按本机当时约定只使用空闲卡，运行中监测冲突；不能把此前的卡号当成可直接使用的设备。

无设备复核：`python3 -B validation/verify_sinkhorn_review.py`。程序从逐卡记录重算分位数和均步，检查结果字段与配对摘要，不能从摘要重建原张量。
