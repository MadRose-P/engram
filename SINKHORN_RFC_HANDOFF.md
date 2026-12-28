# SinkhornMomentum 与主仓训练验证

**2026-12-28** · [Fork 四卡卸载对照](#fork-四卡卸载对照)（主仓 Adam、官方核 TileLang、双融合 Ascend C）· [分段开销](#固定输入开销在哪里)。

**2026-12-26** · [八卡完整模型启动验证](#八卡完整模型启动验证) · [四卡缩比训练器](#fsdpturbo-主仓-a5-卸载基线)。下方三种 Sinkhorn 方案的性能数据来自 12 月 25 日的独立实验。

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

## 单表扩卡与峰值

[单卡](validation/review-20261225-ends/operator1.json) · [双卡](validation/review-20261225-ends/operator2.json) · [四卡](validation/review-20261225-ends/operator4.json) · [测试代码](validation/benchmark_sinkhorn_backends.py)

每个卡数都单独用 torchrun 启动对应数量的进程，每进程一张卡。每个输入、每个实现预热 5 次，计时 30 次；按三个实现循环轮换起跑位置。每次从相同 W/M/G 重放，初态复制和同步在计时外。对每个样本取最慢卡，再算中位数 P50 和升序第 29 项 P95。设备时间来自同一流的 NPU Event，包含真实跨卡归约。墙钟含调用与末尾同步。峰值另做无重放缓存、无 profiler 的单次测量，取各卡最大值。显存按十进制 GB。

**四卡满尺寸稠密输入，单表、每卡 3,000,320 行 × 256。** 这里不含模型和主机搬运，C 与相同后端的 B 执行相同更新，在整步表里测 C。

| 方案 | 实现 | 准备 P50 ms | 五轮 P50 ms | 写回 P50 ms | 设备全段 P50 / P95 ms | 同步墙钟 P50 ms | 单卡张量峰值 GB |
|---|---|---:|---:|---:|---:|---:|---:|
| 官方核·不卸载 | TileLang | 4.56 | 32.40 | 8.43 | 45.37 / 45.51 | 45.60 | 11.537 |
| 双融合·不卸载 | TileLang | 2.90 | 6.41 | 2.28 | 11.60 / 11.72 | 11.86 | 5.421 |
| 双融合·不卸载 | Ascend C | 3.02 | 6.36 | 2.53 | 11.89 / 12.06 | 12.16 | 5.421 |

同为 TileLang，A → B 设备全段 P50 少 **33.77 ms（74.4%）**，每卡少 **6.12 GB**。准备、五轮和写回都更快。节省最多的是五轮归一化：32.40 → 6.41 ms。双融合的两种后端在五轮归一化中都按 256 行分工、四级缓冲、每块调用一次向量函数，最多 16 行一起开方、求倒数。写回也合算最多 16 行的系数。各段 P50 不能直接相加。[准备和写回分开选型](HISTORY.md)

### 命中行、非零梯度行和过筛行

前向读过叫命中，多个贡献相抵后未必有非零梯度。合成实验直接控制非零梯度，不模拟哈希命中。即使本步 G 为零，候选方向仍有 0.9025 × 旧 M，所以有历史动量的行也可能过筛。按 750,080 行为一块，固定种子 1541 重复同一块；其中 450 行约 0.06%，56,256 行约 7.5%。前 256 个活跃行使用单位阵方向，保证确有 FP8 变化。

| 每卡非零 G / 过筛 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|
| 0.06% / 0.06% | 45.37 | 11.61 | 11.91 |
| 0.06% / 7.5% | 45.38 | 11.61 | 11.89 |
| 0.06% / 90% | 45.37 | 11.60 | 11.88 |
| 90% / 90% | 45.38 | 11.59 | 11.88 |
| 100% / 100% | 45.37 | 11.60 | 11.89 |

四卡、固定每卡行数，设备全段 P50，ms。三者都扫描整个分片，过筛比例变化对这段时间影响小。**不能由此推断卸载训练也不受影响**：CPU 需要按过筛行刷新 BF16 查表副本；本轮五档只覆盖设备计算。

### 固定整表和固定每卡是两个问题

同一档 0.06% 非零 G、7.5% 过筛。各列是设备全段 P50，ms。1 卡一行是两条曲线的共同起点。

| 固定量 | 卡数 | 每卡行数 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|---:|---:|
| 共同起点 | 1 | 3,000,320 | 44.66 | 11.45 | 11.75 |
| 整表 | 2 | 1,500,160 | 22.79 | 5.94 | 6.08 |
| 整表 | 4 | 750,080 | 11.59 | 3.15 | 3.21 |
| 每卡 | 2 | 3,000,320 | 45.11 | 11.57 | 11.86 |
| 每卡 | 4 | 3,000,320 | 45.38 | 11.61 | 11.89 |

固定整表时，B 的 TileLang 设备段从单卡 11.45 ms 到四卡 3.15 ms，加速约 3.64 倍。固定每卡时，四卡合计处理四倍的行。不同卡数使用的物理设备见各文件 `cards`；均为单机，不外推到跨机或整网。

## Fork 四卡卸载对照

**2026-12-28，四卡六层双表：差距主要在两版 Sinkhorn 共用的主机处理。** 用 DeepSeek TileLang 替换双融合 Ascend C 后，均步仍比主仓 ActiveRowAdam 多 68.92 ms。固定输入单表回放中，双融合处理 62,207 行时，CPU 准备与写回占 77.1%。这是本机这套卸载实现的结果，不能据此断定 Sinkhorn 算法必然慢这么多。

[训练驱动](validation/benchmark_fsdp_a5_trainer.py) · [Fork d75ee1e](https://gitcode.com/pengshihao/FSDPTurbo/commit/d75ee1e) · [分段回放](validation/benchmark_sinkhorn_offload_phases.py) · [原始分段数据](validation/review-20261228-fork/offloadphases4.json) · [离线复核](validation/verify_fsdp_offload_review.py)

| 同一主仓训练器，卡 0–3 | 均步 ms | 双表更新 P50 / P95 ms | 张量峰值 / 分配器预留峰值 GB |
|---|---:|---:|---:|
| [主仓·卸载 ActiveRowAdam](validation/review-20261228-fork/arPacked4.json) | 124.86 | 5.48 / 6.99 | 0.301 / 0.508 |
| [官方核·卸载 SinkhornMomentum，TileLang](validation/review-20261228-fork/dsPacked4.json) | 193.77 | 70.90 / 105.38 | 0.301 / 1.063 |
| [双融合·卸载 SinkhornMomentum，Ascend C](validation/review-20261228-fork/acPacked4.json) | 192.05 | 72.34 / 106.91 | 0.301 / 0.508 |

六层 PTB、两张表、每卡每表 3,000,320 行。固定 0–3 号卡，依次独立启动官方核、双融合、主仓。每组预热 6 步、连续计时 30 步。使用相同的检查点切片、初始表摘要、学习率调度、ElasticBuffer、全局梯度裁剪、FSDP/EP/VP=4 及主干 AdamW。三组成功运行和回放期间，守护记录均未观察到同卡其他进程。均步取最慢卡的窗口除以 30，双表更新用优化器前后钩子记录墙钟，每步取最慢卡。双融合均步少 1.73 ms，更新 P50 却多 1.43 ms；只有一个窗口，不支持声称整步稳定提速。差值均从原始数据算出，表中数字已四舍五入。

主仓只更新当前有梯度的行。两版 Sinkhorn 都使用 Fork 的同一优化器，把本步和历史行并集整理到 CPU，打包为 FP8 W、FP32 M、BF16 G 后传到 NPU，再取回 W、M 和掩码，按过筛行刷新 BF16 表。仅在实验进程中注册 DeepSeek 四类原核及已有的行范数、权重写回适配核；其余 CPU 路径、每表六次 VP 求和及裁剪顺序一致。这里的“官方核”指设备核，卸载和训练接入由项目提供。

| 双表更新，逐步取最慢卡后求均值，ms | 第 7–16 步 | 第 17–26 步 | 第 27–36 步 |
|---|---:|---:|---:|
| 主仓·卸载 | 5.58 | 5.74 | 5.48 |
| 官方核·卸载 | 48.88 | 72.52 | 104.51 |
| 双融合·卸载 | 46.48 | 71.70 | 97.52 |

### 固定输入：开销在哪里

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

### DeepSeek 的说法与公开实现

[原始 Engram 论文表 5 的优化器配置](https://arxiv.org/pdf/2601.07372#page=33)采用 Adam 更新 Engram 嵌入。[DeepSeek-V4.1-Flash §2.5 和算法 1](https://arxiv.org/pdf/2609.19969#page=15)才引入动量加 Sinkhorn 的方案，明确只需一个动量状态，并报告经验表现优于 Adam；这里没有给出相对 CPU ActiveRowAdam 的每步毫秒、吞吐或到达同一 loss 所需时间。报告的有效步长为调度学习率 × 0.18，Fork 当前直接用调度学习率。两组 Sinkhorn 均沿用 Fork 规则，本次不评价收敛。[§3.1.3](https://arxiv.org/pdf/2609.19969#page=18)还说明了 FP8 查表、跨副本分摊状态、预取及通信重叠；本次测的是主仓 BF16 Host 表的更新适配。

2026-12-28 核对 [DeepSeek TileKernels 的 Ascend 实现](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py)，远端 main 仍是 370fc7f，与固定版本一致。本次未找到更新的完整训练优化器。

### 复现四卡

沿用下文主仓 CANN 9.3.0 环境和 1017 检查点，Fork 取 d75ee1e；补充 TileLang 0.1.16、ml-dtypes 0.5.1、NumPy 1.26.4。将 `FSDP_SRC` 和 `TILEKERNELS_ROOT` 指向 Fork 和 TileKernels 源码，`PTB_DATA` 和 `DS_CHECKPOINT` 指向语料与检查点，`OUT` 指向新的输出目录。按机器规则取得同一组四卡后依次运行：

```bash
export PYTHONPATH="$FSDP_SRC:$TILEKERNELS_ROOT:$PYTHONPATH"
export TILELANG_DEFAULT_TARGET=ascend HCCL_ALGO='reducescatter:sole{mesh}'
run_ptb() {
    torchrun --standalone --nproc-per-node=4 validation/benchmark_fsdp_a5_trainer.py \
      --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" "$@"
}
run_ptb --sinkhorn --sinkhorn-backend tilelang --output "$OUT/dsPacked4.json"
run_ptb --sinkhorn --output "$OUT/acPacked4.json"
run_ptb --output "$OUT/arPacked4.json"
torchrun --standalone --nproc-per-node=4 validation/benchmark_sinkhorn_offload_phases.py \
  --output "$OUT/offloadphases4.json"
```

仓库根目录执行 `python3 -B validation/verify_fsdp_offload_review.py` 即可离线重算归档数据。上一版有同卡干扰的结果保留在同目录的 `paired*.json` 中，不混入本次比较。此前[单卡打包对全表核验](validation/review-20261228-fork/packing.json)覆盖空输入、仅历史行、稀疏和稠密五档。

**八卡 10 层单表：等待资源，未启动。** [驱动](validation/benchmark_fsdp_a5_8p.py)使用主仓 `config_8p_A5.json`，保留 384,006,168 行 × 256 的完整单表、32 个路由专家、默认图文输入管线；准备预热 2 步、计时 3 步。12 月 28 日卡池服务不可达，等待 25 分钟未获得全空闲的 8 卡，未启动训练，也没有八卡耗时或显存数据。下节的 40 层 OOM 属于另一套配置。

## 八卡完整模型启动验证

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

**复核。** 本组和下方主仓四卡验证使用隔离的 CANN 9.3.0、Python 3.12.16、PyTorch 2.10.0、torch_npu 2.10.0.post7、Transformers 5.22.2、triton-ascend 3.6.0.post3、cann-ops-transformer 1.0.0、MindSpeed-Ops 5e9ab7c。将 `FSDP_SRC` 指向 1151be9，`DS_CHECKPOINT` 指向 1017 目录。仅核算容量不占卡：

```bash
python validation/check_fsdp_a5_full.py --source "$FSDP_SRC" --checkpoint "$DS_CHECKPOINT" --hbm-gib 96
```

启动时使用主仓的 `generate_mock_data_for_vlmodel.py` 生成 64 条样本，每条两张 512 × 512 图、目标文本长度 4096，保留主仓批大小 1、最大序列长度 4096。对照上方启动记录替换 `config_A5.yaml` 的六个路径，采用 `run.sh` 的 CPU 亲和性、HCCL 端口和任务队列设置。未设置额外 HCCL 算法，未改变算子选择、精度、重计算、主干卸载、并行或全局裁剪。启动前确认卡池不可达且服务未启用，等八卡持续空闲后再次检查，运行中未观察到同卡其他进程，退出后确认已释放。

## FSDPTurbo 主仓 A5 卸载基线

这是主仓已有的 **ElasticBuffer + ActiveRowAdam**，独立于下方三种 SinkhornMomentum 实现。固定 [Ascend/FSDPTurbo 主仓 1151be9](https://gitcode.com/Ascend/FSDPTurbo/tree/1151be92ba7eaf894744f61f1206b36f93b927ba)，从 [config_A5.yaml](https://gitcode.com/Ascend/FSDPTurbo/blob/1151be92ba7eaf894744f61f1206b36f93b927ba/examples/deepseek_v41/config_A5.yaml) 读算子和优化器设置。主仓查表时按请求取行，反向把行梯度送给该分片的持有者，CPU 上的 Adam 只更新有稀疏梯度的行。它没有我们卸载版的整表 W/M 往返、稠密 G 或全表归一化。

**共同负载。** 单机四卡，六层文本主干，宽 256、4 个注意力头，两个接入点（索引 1、4），每卡每表 3,000,320 × 256，英文 PTB 每卡 4 条序列，每条 129 个输入位置、128 个预测目标。沿用种子 1541 和检查点 1、14 层的切片初始化。前 6 步预热，随后 30 步计时。均步取最慢卡窗口墙钟除以 30，P50/P95 先逐步取最慢卡；显存取四卡中最大的 PyTorch 已分配张量峰值，另列分配器预留峰值，均为十进制 GB。完整八卡多模态样例的数据、模型及并行规模与本试验不同。

**设备和主机分别记账。** 每卡主机持有两张锁页 BF16 表（共 3.072 GB）和四个 FP32 Adam 状态矩阵（共 12.289 GB），合计约 **15.36 GB**，不含进程本身、稀疏梯度和通信工作区。张量显存不包括所有 HCCL、运行时或 ElasticBuffer 原生分配，不能当成整卡 HBM。每个进程检查两张表的参数已变化、两个矩均在 CPU、优化器步号为 36、没有遗留梯度。各卡的 `audit` 记录实际调用的后端，以及两张表在训练模式下建立的 ElasticBuffer 容量。

**主仓训练器（四卡缩比，已跑通）。** [驱动](validation/benchmark_fsdp_a5_trainer.py)继承主仓 `DeepseekV41Trainer`，替换缩比模型参数和 PTB 输入，记录每步数据。模型包装、训练循环、裁剪、优化器和调度使用主仓实现。FSDP、EP、VP 都是 4，去掉视觉模块和采样分析。注意力、mHC、位置编码、路由和查表按实际调用核验。两张表在每个进程上均有更新，两个 Adam 状态保留在 CPU。以下两行都指定 `HCCL_ALGO='reducescatter:sole{mesh}'`，用于处理本机四卡默认 ReduceScatter 建链超时。第二行用于回看旧形状，不作为默认基线。

| 注意力配置（头宽 / 旋转维度 / 窗口） | 均步 ms | 每步 P50 / P95 ms | 已分配 / 预留峰值 GB | 30 步中触发裁剪 |
|---|---:|---:|---:|---:|
| [A5 默认算子，Ascend C，512 / 64 / 128](validation/review-20261226-fsdpturbo/a5trainer4.json) | 128.23 | 131.79 / 138.73 | 0.301 / 0.508 | 30 |
| [原小模型，eager，64 / 32 / 129](validation/review-20261226-fsdpturbo/a5trainer_original4.json) | 126.50 | 129.08 / 136.05 | 0.317 / 0.436 | 27 |

复现主仓四卡缩比时使用上述主仓环境、PTB 数据和 1017 检查点，按机器规则取得四卡后运行 `torchrun --standalone --nproc-per-node=4 validation/benchmark_fsdp_a5_trainer.py --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --output "$OUT/a5trainer4.json"`，设置上面的 HCCL 算法。下面的自写循环和后文 12 月 25 日的 Sinkhorn 测试均与此训练器的工作负载不同。

**主干算子对照（自写训练循环）。** [驱动](validation/benchmark_fsdp_host_ptb.py)使用主仓模型和优化器，主干参数复制，驱动负责平均梯度、全局裁剪、调用更新。两组均使用 A5 的 BF16 输出头、Triton 位置编码、Ascend C mHC、eager 路由和门控、ElasticBuffer 查表和反向、AdamW + ActiveRowAdam、余弦调度和全局裁剪 1.0。A5 的 Ascend C SparseFlashMla 要求注意力头宽 512，反向使用窗口 128。表宽一直是 256。

| 注意力配置（头宽 / 旋转维度 / 窗口） | 均步 ms | 每步 P50 / P95 ms | 已分配 / 预留峰值 GB | 30 步中触发裁剪 |
|---|---:|---:|---:|---:|
| [A5 默认算子，Ascend C，512 / 64 / 128](validation/review-20261226-fsdpturbo/a5default4.json) | 126.47 | 126.96 / 138.93 | 0.439 / 0.533 | 26 |
| [原小模型，eager，64 / 32 / 129](validation/review-20261226-fsdpturbo/a5original4.json) | 122.54 | 124.06 / 135.20 | 0.444 / 0.545 | 25 |

此前的 [741.59 ms](validation/review-20261226-fsdpturbo/host4.json) 和 [开启裁剪的 743.27 ms](validation/review-20261226-fsdpturbo/clip4.json) 使用 PyTorch `host_offload`、eager mHC 和位置编码、另一套主干精度和训练配方，仅作兼容记录。下方 Sinkhorn 三方案又使用另一份框架源码和主干配置。不能将不同组的整步时间相减，归因于单个算子、卸载或优化器。

## 双表整步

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

### 单表省下的时间，怎样对应到整步？

四卡，先比较同为 TileLang 的前两列，再看 B 的 Ascend C 实现。两张表**依次更新**，因此时间可以粗略按两次估计，但两张表能复用临时空间，峰值不能乘二。差值和比例先按原始数据计算，再四舍五入。

| 计时范围 | 官方核·不卸载 TileLang | 双融合·不卸载 TileLang | 双融合·不卸载 Ascend C |
|---|---:|---:|---:|
| 稠密单表更新，设备 P50 | 45.37 ms | 11.60 ms | 11.89 ms |
| 训练中梯度就绪至更新结束，墙钟 P50 | 93.07 ms | 25.59 ms | 26.20 ms |
| 六层双表完整训练步，窗口均值 | 802.13 ms | 735.25 ms | 734.05 ms |

同为 TileLang，单表省 33.77 ms，两次粗估省 67.54 ms。训练里从梯度就绪到更新结束，实测少 67.48 ms，这段还包括主干 AdamW。整步均值少 66.88 ms，包含前向、反向、梯度归并等。三种口径的输入、计时边界和统计方法不同。主表中每个组合各取一个完整窗口，不能把这些差额精确分摊给单个核。

### 如何看共享机上的波动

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

## 正确性与 MindStudio

- 每组计时前另做全量对照。四卡满尺寸每档 3,072,327,680 个权重字节，B 两种后端相对 A 的权重字节差、动量数值差和掩码差均为 0，并检查实际权重变化、非有限值和预期过筛行数。按卡数分别比较，未假设跨卡数逐位相同。
- 六层训练在同卡数、同批次中，五次运行逐步全局平均 loss 和末步主干、各表 W/M/掩码的全量字节摘要一致。排空后，C 的两张 BF16 查表副本逐元素等于 FP8 权重的解码值。[两档步长、边界和独立加载测试](SINKHORN_PRECISION.md)。
- [下载四卡 rank 0 的 MindStudio 包](validation/review-20261225-ends/mindstudio.zip)。三个目录分别有 `ascend_pytorch_profiler_0.db` 和 `kernel_details.csv`。打开 Stream 61，`official` 看任务 72965/72966（动量、行长度）、73061/73062（finalize、更新 W）；`tilelang` 看 73094/73189（融合准备、融合写回）；`ascendc` 看 73221/73316（Phase0、Phase2），中间搜索 `balanceRows`、`reduceColumns`。注意：三个 CSV 各有 7 条 `hcom_allReduce`。动量核前的一条是测试驱动的 `dist.barrier()`，表更新内是筛行 1 次、列平方和 5 次。采样独立于计时，每份采样的解析器均提示有 4 条不完整内存记录，峰值取框架单独测量。库通过 SQLite 完整性检查。

[单独验证 DDR 映射搬运](SINKHORN_OVERLAP.md#映射-ddr把-t4-的搬入交给向量核)：两微批累积，使用主仓全局裁剪；与本页主表的训练窗口不同。

## 复现环境与命令

以下为 **12 月 25 日三种 Sinkhorn 方案** 的环境。12 月 26 日主仓训练器使用[独立环境和启动参数](#八卡完整模型启动验证)。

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
