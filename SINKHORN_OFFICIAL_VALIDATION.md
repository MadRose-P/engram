# SinkhornMomentum 与 DeepSeek 官方参考的数值对照

**同事版的 256 维 FP8 DDR 更新通过了独立的短程数值对照。** 参考侧直接执行 DeepSeek 公开的三个 PyTorch 函数，被测侧执行同事的双 NPU 分片实现。连续 32 步，两条训练轨迹的掩码、FP8 权重、训练 loss 和固定批次验证 loss 每一步都相同。舍入到 FP8 之前也比了更新方向，全程最大绝对误差为 **2.86 × 10⁻⁶**。这给出了比单看最终 loss 更具体的验收证据。[双卡逐步原始数据](validation/official_reference_training.csv)

本文前半部分用官方 PyTorch 参考验证同事版 FP8 全 DDR；后半部分的 TileLang 性能实验对应[四种方案](README.md#四种方案)中的官方核·不卸载和双融合·不卸载。分块、核内重算和仅融合写回是单列的中间版本。

## 哪一部分来自官方

以前的验证把同事写的整表 PyTorch 版本和同事写的分片加速版本作对照。它能发现分片、搬运或写回实现引入的回归。假如两份代码都把最后的缩放写成相同的错误值，这个对照也可能通过。这次参考侧的核心计算来自 DeepSeek 仓库的固定提交 `370fc7fc`。DeepSeek 自己的单测也用这三个参考函数检验其设备子算子。[官方 PyTorch 源码](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/torch/engram.py) · [官方测试](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tests/engram/test_engram_sinkhorn.py)

| 一步更新中的计算 | 本次参考值从哪里来 |
|---|---|
| 旧动量和梯度 → 新动量、本步候选方向 | 官方 `engram_sinkhorn_momentum_update_ref` |
| 按候选方向的行长度求阈值、屏蔽微小行 | 本项目按论文在完整逻辑表上计算。分母含真实零行，物理填充不进入参考表 |
| 一轮行归一化、随后各列的平方和 | 官方 `engram_sinkhorn_step_ref`。它更新行缩放系数，沿完整行维度求每列平方和 |
| 用列平方和更新列缩放系数、决定循环次数 | 本项目按配方调度。对掩码后全零的列，固定其缩放系数为零，避免反复除以极小的 ε 导致累积系数过大而溢出 |
| 最后一次行归一化、乘逻辑列宽的平方根 | 官方 `engram_sinkhorn_finalize_ref`，调用端传入列宽平方根 |
| 乘 Engram 学习率及 0.18、扣减权重、舍入到 FP8 | 本项目的整表参考适配。输入端将同一份 FP8 梯度解码为 FP32 供官方函数读取，输出端在 CPU 按 E4M3FN 格式饱和、舍入权重 |

参考侧直接从 DeepSeek 的源码加载数学函数。加载器先用 SHA-256 校验官方两个完整源文件，再从语法树执行原样的函数定义及官方设备识别函数。这样可以在没有 TileLang 的环境里运行官方 PyTorch 实现。此次参数取同事版的 β=0.9、τ=0.01、ε=10⁻⁸、5 次交替归一化、Engram 组学习率 0.001 和 γ=0.18。两端采用相同配方，才能把实现误差和配方差别分开。[整表适配代码](validation/deepseek_sinkhorn_reference.py) · [论文 Algorithm 1](https://arxiv.org/html/2609.19969v1#S2.SS5) · [被测 FSDPTurbo 提交](https://gitcode.com/sparse/FSDPTurbo/tree/9b22bb4e929ba85b53a7713181630e83a61058fa)

## 双卡怎样对照列归一化

两层随机初始化的 DeepSeek-V4.1 在 CPU 上完成前向和反向。Engram 表有 2,048 行、256 列，两进程各持有连续的 1,024 行。两条轨迹使用相同初始化和相同合成 token 批次，各自保存权重和动量、各自进行下一次反向。

- **参考侧**把各进程持有的 W、G、M 拼成整表，在每个进程对应的 NPU 上用上述官方 PyTorch 函数算一次完整方向。每列的 2,048 个值都在同一张卡上，列平方和可以直接求。
- **同事版**保持行分片。每张 NPU 先沿自己持有的行求 256 个列平方和，再用 HCCL 把两卡结果逐列相加。例如某列两卡分别得到 9 和 16，全表该列长度应为 5，两卡都要用这个数归一化。同事版完成本地权重写回后，我们直接读出这次更新实际留下的 FP32 方向缓冲，再与参考整表的对应行比较。[双轨训练脚本](validation/compare_sinkhorn_training.py) · [被测分片实现](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/ddr.py)

| 逐步指标 | 32 步、两个分片上的结果 |
|---|---:|
| 写回前方向 Δ 的最大绝对误差，已乘 √256，尚未乘学习率及 γ | 2.86 × 10⁻⁶ |
| 方向差的 L2 长度 / 参考方向的 L2 长度，取各步各分片最大值 | 9.27 × 10⁻⁸ |
| 新 FP32 动量的最大绝对误差 | 5.82 × 10⁻¹¹ |
| 掩码不同的行数、写回后 FP8 编码不同的字节数 | 每步均为 0 |
| 写回前训练 loss、写回后固定批次验证 loss 的绝对差 | 每步均为 0 |
| 第 32 步写回后的验证 loss，两进程按 token 平均 | 两侧均为 4.146051 |

初始种子 1541，32 步合计 1,920 个训练目标 token。两端梯度均按单位 scale 转为 FP8。第 1 步全表确有 15 个权重字节发生改变，第 32 步有 567 个。表中的“不同字节数”比较的是同一步的两种实现，“发生改变”比较的是同一实现写回前后的权重。另在 CPU 用同一官方参考对照同事的通用 CPU 入口跑完 32 步，权重、掩码和两种 loss 也逐步相等。[逐步原始数据](validation/official_reference_training.csv)

## 168、256、768 列分别测了什么

另用已知梯度直接驱动算子，两侧各自把上一步的 W、M 带入下一步。每组一张 37 行逻辑表，同事侧另有 2 行物理填充，故意给填充区大梯度并检查它保持原样。输入覆盖稠密梯度和历史动量、含真实零行与全零列的稀疏梯度、全零梯度加零动量。W/G 分别测试 FP32、BF16、单位 scale FP8，M 均为 FP32。三种归一化配方分别使用同事默认值、论文的 β/τ/ε/K，以及一个放大 ε 的诊断值 0.025，可以检出在错误位置加 ε 的情况。三个配方共享测试用学习率。[用例与断言](validation/compare_deepseek_sinkhorn.py)

| 设备与入口 | 实测范围 | 结果 |
|---|---|---|
| CPU 通用入口 | 81 组，每组连续 3 步，共 243 步 | 掩码和 FP8 权重编码全部一致 |
| 单 NPU 通用入口 | 168 和 768 列均测三种精度。256 列另测 FP32 和 BF16，共 216 步 | 掩码和 FP8 权重编码全部一致 |
| 单 NPU 的 256 列 FP8 DDR 专用入口 | 同事默认及放大 ε 两种配方，共 18 步。该入口要求 β=0.9 | 掩码和 FP8 权重编码全部一致，量化前方向最大绝对误差 9.54 × 10⁻⁷ |

上述算子用例跨设备、跨精度的动量最大绝对误差为 5.96 × 10⁻⁸，权重最大绝对误差为 7.45 × 10⁻⁹。逐元素检查时，掩码及 FP8 权重编码要求精确相同。浮点方向的绝对、相对容差均取 10⁻⁵，动量均取 2 × 10⁻⁶。这是本次对照采用的验收口径。168 列与 768 列有各自的实测值，两个宽度均走通用入口。全 DDR 专用路径的证据对应 256 列。[算子逐组数据](validation/official_reference_cases.csv)

## 这组结果能用来验收什么

在上述配方、宽度和输入下，**同事版的数学更新有了外部来源的精度基线**。对于用户最关心的跨卡列归约，双卡分片路径与整表直接求和产生了高度一致的 FP32 更新方向。量化前和量化后的观测可以回答不同的问题。看 FP32 方向能发现会被 FP8 舍入吞掉的小差异，看 FP8 权重则能确认下一步训练实际读到的数值。

DeepSeek 还发布了 CUDA 和昇腾的 TileLang 高性能子算子。其 `step_reduce` 汇总一张设备上的并行计算单元生成的局部列统计。跨卡通信、全表阈值、学习率及权重写回由调用端接入。前面的数值对照使用官方 PyTorch 参考函数。下节记录直接调用官方昇腾核的目标形状测试。[官方设备入口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py)

## 官方昇腾 TileLang 核在每卡 300 万行 × 256 维的性能

2026-12-14 在四张 Ascend 950DT 上按行分片更新一张合计 1,200 万行的表。测试调用 DeepSeek 提交 `370fc7fc` 中原样的动量、行归一化、卡内列归约和最终方向核。调用端负责阈值、HCCL 跨卡归约与 FP8 权重写回。环境用本机 CANN 9.2.1、PyTorch 2.10.0、torch_npu 2.10.0.post7 和单独安装的 TileLang 0.1.16，验证范围为这四个核。TileKernels README 为整个仓库声明的最低版本是 CANN 9.3 和 PyTorch 2.13。[官方依赖与硬件要求](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/README.md#requirements) · [实测脚本](validation/benchmark_sinkhorn_tilelang.py)

每组预热 5 次、测量 30 次，每个样本取四卡中最慢的一张。计时从数据常驻 HBM、重置输入并完成 barrier 后开始，到更新权重并同步设备后结束。区间覆盖精度转换、阈值、HCCL 归约与权重写回。CPU → NPU 初始化、样本间重置和主干前后向均在区间之外。表中 HBM 指单卡 PyTorch 张量分配峰值，单位为十进制 GB。[逐步计时和显存数据](validation/benchmark_sinkhorn_tilelang_results.json)

| 路径 | 归一化次数 K | 梯度存储 | P50 | P95 | 单卡 HBM 峰值 |
| --- | ---: | --- | ---: | ---: | ---: |
| 官方 PyTorch 参考，HBM | 5 | FP8 | 53.25 ms | 53.91 ms | 16.97 GB |
| 官方核·不卸载 | 5 | FP8 | 34.86 ms | 35.75 ms | 13.88 GB |
| 官方核·不卸载 | 11 | FP8 | 54.20 ms | 54.67 ms | 13.88 GB |
| 官方核·不卸载 | 11 | BF16 | 52.50 ms | 53.17 ms | 14.65 GB |

四组均使用 FP8 权重与 FP32 动量。FP8 梯度在计时内转成 FP32 后传入官方动量核。BF16 组把相同的梯度数值以 BF16 常驻，动量核直接接收 BF16。两种配方都在每卡 1,024 行上通过官方参考对照，含每卡 4 个应被屏蔽的行。目标形状的 K=5 对照额外抽取每卡 257 行，共 263,168 个元素。FP8 权重编码差异为 0 字节，FP32 动量最大绝对差为 0。[原始结果](validation/benchmark_sinkhorn_tilelang_results.json)

目标形状每卡有 7.68 亿个元素。论文迭代配方下，单次更新的峰值为 **13.88–14.65 GB/卡**，其中常驻 W/G/M 为 4.61–5.38 GB，更新新增约 **9.27 GB**。默认 `finalize` 产生整片 FP32 方向，基准的 FP8 写回也会暂时生成 FP32 权重结果，两者按每参数 4 字节各占约 3.07 GB。若 6 GB 指常驻预算，基准的常驻量在预算内。若 6 GB 指更新总峰值或额外工作区预算，这一调用方式超过预算。四卡实测验证了目标单卡形状，1024 卡更新时的集体通信及最重流水线阶段的峰值还需在目标训练配置中核对。

### 与此前 54 ms 和 122 ms 的关系

此前的 **54.22 ms** 来自官方 PyTorch 参考函数，W/G/M 已在 HBM。**122.05 ms** 来自项目的 DDR 分块方案，计入每步 DDR 与 NPU 间的搬运、CPU/NPU 计算、归约和同步写回。这两个 P50 均取前两轮。随后在同一四卡租约内，用相同输入和 K=5 比较 HBM 方案，官方核·不卸载为 **34.86 ms**，官方 PyTorch 参考为 **53.25 ms**。两组旧数据的计算实现和计时边界都不同，约 68 ms 的时间差无法直接归到 DMA。[此前 24 核计时原始数据](validation/benchmark_sinkhorn_placement_24core_results.json) · [官方高性能核同场复测](validation/benchmark_sinkhorn_tilelang_results.json)

## 全 HBM 的显存优化探索

本轮沿用每卡 300 万行 × 256 维、FP8 权重、BF16 梯度、FP32 动量和 K=11。官方核·不卸载调用四个官方昇腾核。每种方案在同一组设备和输入上计时，预热 5 步并测 30 步，每步取最慢卡的时间。计时覆盖动量更新、阈值、行列迭代、HCCL 和 FP8 权重写回。

以下把动量更新得到的 FP32 候选方向记为 A。每卡有 7.68 亿个元素，一张完整的 A 占 3.072 GB。三个方案的权重、梯度和动量均留在 NPU 的 HBM 内。

| 路径 | 每步具体做什么 | 省下哪里，时间花在哪里 |
| --- | --- | --- |
| 官方核·不卸载 | 官方动量核生成整片 A，行列归一化反复读 A，官方 `finalize` 生成整片最终方向，调用端将权重转 FP32 更新后舍入到 FP8 | 写回时 A、最终方向、FP32 权重同时存活，三张全表合计约 9.216 GB |
| 分块写回 | 调用端保留整片 A，循环取一块调用官方 `finalize`，马上更新对应权重，再处理下一块。四个官方子算子均原样使用 | 最终方向和 FP32 权重从全表缩到一个块。五轮行列迭代仍可直接读 A，因此省显存的同时也有机会提速 |
| 按块重算 | 先按块更新 M 并收集行范数。阈值确定后，每轮从更新后的 M 和 BF16 梯度 G 重建当前块的 `A = βM + (1−β)G`，把各块列平方和加齐再跨卡求和，最后也按块重建并写回 | 又省去整片 A。代价是每轮都要为各块启动重算、归一化及归约，并将临时 A 写入 HBM 再读回 |
| 行归一化核内重算 | 把上述重算加入官方昇腾行归一化核。核从 HBM 读 G、M，在片上算出 A，直接用于行归一化和列平方和。动量、卡内列归约、最终归一化沿用官方核 | 五轮迭代省去临时 A 的写回、重读和逐块启动。初始化与最终写回仍然分块，最后阶段仍会同时持有三个 FP32 块 |

所有路径都使用同一个全表阈值。K=11 对应五轮行列归一化及最后一次行归一化。每步跨卡归约一次全表行范数总和，每轮再归约一次 256 个 FP32 列平方和。表中整片与分块指每张卡的本地分片。[官方核·不卸载的调用](validation/benchmark_sinkhorn_tilelang.py) · [三个方案的实现](validation/benchmark_sinkhorn_tilelang_memory.py) · [修改后的行归一化核](validation/sinkhorn_tilelang_recompute.py)

先用四卡、每卡 16,384 行、每块 2,048 行和固定的零梯度零动量行做全量对照。三种方案的 16,777,216 个 FP8 权重编码、FP32 动量和行掩码均与官方核·不卸载一致。[小表原始结果](validation/benchmark_sinkhorn_tilelang_memory_smoke.json)

### 每卡 300 万行的双卡实测

满尺寸首轮在 HCCL 同步时报错，同账号两项作业当时共用了同一租约。下表取独立租约下完成的两张 950DT 复测，包含双卡 HCCL 归约。每组使用相同的随机输入，并每隔 313 行设置一行零梯度和零动量。W/G/M 在每步开始时已占 **5.376 GB/卡**。HBM 峰值采用 PyTorch 张量分配器的 `max_memory_allocated`，包含这 5.376 GB，整机显存、分配器保留空间及训练主干另计。[满尺寸原始结果](validation/benchmark_sinkhorn_tilelang_memory_results.json)

| 路径 | 每块行数 | P50 | P95 | 单卡 HBM 峰值 | 相对基线 |
| --- | ---: | ---: | ---: | ---: | --- |
| 官方核·不卸载 | 整片 | 52.19 ms | 52.41 ms | 14.650 GB | 基线 |
| 分块写回 | 65,536 | 47.81 ms | 48.07 ms | 8.627 GB | 显存降 41.1%，P50 降 8.4% |
| 分块写回 | 131,072 | 49.73 ms | 49.99 ms | 8.761 GB | 显存降 40.2%，P50 降 4.7% |
| 按块重算 | 65,536 | 85.57 ms | 105.22 ms | 5.610 GB | 显存降 61.7%，P50 增 64.0% |
| 按块重算 | 131,072 | 86.86 ms | 90.35 ms | 5.811 GB | 显存降 60.3%，P50 增 66.4% |
| 行归一化核内重算 | 65,536 | 67.48 ms | 71.72 ms | 5.622 GB | 显存降 61.6%，P50 增 29.3% |
| 行归一化核内重算 | 131,072 | 60.09 ms | 64.32 ms | 5.823 GB | 显存降 60.3%，P50 增 15.1% |

每种配置另外从相同输入跑完整一步，两卡逐元素比对 **15.36 亿个 FP8 权重编码**和同形状的 FP32 动量，以及 **600 万行掩码**。六种配置的权重编码差异和掩码差异均为零，FP32 动量最大绝对差为零。此处是单步算子校验。此前的 32 步连续训练验证属于上文的 FSDPTurbo 路径。[满尺寸逐步计时与全量对照](validation/benchmark_sinkhorn_tilelang_memory_results.json)

**若 6 GB 是 Engram 更新的张量峰值预算**，本轮最快的预算内方案是每块 131,072 行、在行归一化核内重算。它把峰值从 14.650 GB 降至 5.823 GB，双卡更新 P50 增加 7.90 ms，距 6 GB 余约 177 MB。若单卡有约 8.63 GB 的张量预算，仅改调用端分块写回就能在本次测量中同时降低显存与步时。两项结论以双卡合成数据的优化器更新为范围，1024 卡训练整步的显存和通信需在目标配置下测量。

## 四卡连续训练对照

本实验用同一组 4 张 950DT 训练两层 DeepSeek-V4.1 小模型，主干宽度为 32，第二层含一个 Engram。三种优化各测 65,536 和 131,072 两种块大小，每种配置用两个初始化种子各连续训练 128 步。同一种子下，各方案从相同权重出发，复用相同的分卡训练和验证数据。每组对照在开始和结束时各跑一次官方核·不卸载。W/G/M 常驻 HBM，梯度来自下一词预测的反向传播。主干 AdamW 学习率为 0.001。Engram 用 FP8 权重、BF16 梯度、FP32 动量和 K=11，写回系数为 0.00018。主干 mHC 在本机使用 NPU 上的 PyTorch eager 实现，各组共用同一主干。[实验脚本](validation/compare_sinkhorn_tilelang_training.py)

每卡分配 300 万行 × 256 维，Sinkhorn 每步遍历全表。小模型共有 2,048 个可寻址哈希桶，每卡 512 个，均匀分散在物理分片内。每卡每步训练 2 条长度 16 的合成序列，四卡每步合计 120 个预测目标，每条训练轨迹共 15,360 个。验证使用独立生成且固定的每卡 4 批序列。这个设置检验目标表尺寸下的短程、稀疏梯度训练。10T 实际语料的访问密度、长程收敛和训练整步耗时仍需实训验证。

### 训练与验证 loss

六种配置在两个种子下，都与各自的官方核·不卸载逐步一致。每条轨迹核对 128 个训练 loss 和 17 个验证 loss（含第 0 步），最大绝对差为 0。逐步对照全部 2,048 个可寻址行，FP8 权重编码差异为 0 字节，FP32 动量最大绝对差为 0，掩码差异为 0 行。其余物理行每步均未通过阈值。第 128 步两个种子分别有 6,236 和 6,269 个权重字节与初始值不同，均有 1,262 行通过阈值。下表每个种子只列一条曲线。

| 初始化种子 | 训练 loss，前 16 步均值 → 末 16 步均值 | 验证第 0 步 | 第 32 步 | 第 64 步 | 第 96 步 | 第 128 步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1541 | 4.569827 → 2.174916 | 4.642458 | 4.011191 | 3.227196 | 2.513509 | 1.994603 |
| 1542 | 4.540195 → 2.176079 | 4.636018 | 4.002630 | 3.188738 | 2.544359 | 2.062114 |

![两个初始化种子的四卡训练与验证 loss](validation/sinkhorn_four_card_training_loss.png)

训练曲线显示最近 8 步的平均交叉熵，验证曲线显示每 8 步对固定验证集的测量值。两者均取四卡平均。逐步核对使用未经平滑的训练 loss。

### 一次更新与训练整步的耗时

每步在四卡对齐、NPU 同步后开始计时。Engram 更新计时从 BF16 梯度就绪开始，到动量、阈值、行列归一化、HCCL 归约和 FP8 权重写回完成并同步为止。训练整步另含模型前向、反向、按行汇总 Engram 梯度、主干梯度同步和 AdamW 更新。验证、调试快照和与官方核·不卸载的逐元素比较均在计时区间之外。每步取最慢卡，跳过每条轨迹的前 8 步后合并样本。每个优化配置有 240 个计时样本，官方核·不卸载含重复对照，共 960 个。

显存列按每卡 W/G/M 的 5.376 GB 加上更新区间内 PyTorch 张量相对入口的最大新增占用计算，单位为十进制 GB。模型主干、HCCL 自有缓冲和分配器保留空间另计。

| 方案 | 每块行数 | Engram 更新 P50 / P95（ms） | 训练整步 P50 / P95（ms） | 整步 P50 相对同场基线，种子 1541 / 1542（ms） | Engram 峰值（GB/卡） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 官方核·不卸载 | 整片 | 52.57 / 52.82 | 127.60 / 143.45 | 基线 | 14.649 |
| 分块写回 | 65,536 | 48.17 / 48.40 | 119.32 / 127.19 | −8.52 / −6.04 | 8.626 |
| 分块写回 | 131,072 | 49.88 / 50.20 | 131.65 / 142.38 | −2.28 / −2.25 | 8.761 |
| 按块重算 | 65,536 | 97.21 / 134.93 | 171.51 / 212.91 | +45.09 / +43.45 | 5.609 |
| 按块重算 | 131,072 | 86.51 / 88.74 | 163.07 / 176.07 | +34.43 / +29.19 | 5.811 |
| 行归一化核内重算 | 65,536 | 69.09 / 72.68 | 147.68 / 170.17 | +20.24 / +12.10 | 5.621 |
| 行归一化核内重算 | 131,072 | 61.68 / 63.02 | 134.62 / 142.32 | +6.57 / +10.14 | 5.823 |

绝对耗时取合并样本的分位数。增减量按同种子、同批运行开头的官方核·不卸载配对计算。八条官方核·不卸载的更新 P50 落在 52.54–52.68 ms，整步 P50 落在 123.57–138.14 ms。整步受主干和主机调度波动影响，特别是 131,072 行分块写回，两次与同场基线相比都快约 2.3 ms。

**6 GB/卡以内，131,072 行核内重算耗时最低。** 其 Engram 更新相对两次同场基线分别增加 8.96 和 9.15 ms，训练整步分别增加 6.57 和 10.14 ms（5.1% 和 8.1%）。峰值为 5.823 GB，距 6 GB 约有 177 MB。若有 8.626 GB 可用，65,536 行分块写回的更新在两个种子下均快 4.39 ms，整步分别快 8.52 和 6.04 ms。所有优化均在 NPU 的 HBM 中完成更新。

四份原始记录包含每步训练 loss、验证点、耗时、权重与动量差异、掩码和更新工作区峰值。[种子 1541 第一组](validation/compare_sinkhorn_tilelang_training_results.json) · [种子 1541 第二组](validation/compare_sinkhorn_tilelang_training_alternate_results.json) · [种子 1542 第一组](validation/compare_sinkhorn_tilelang_training_seed1542_results.json) · [种子 1542 第二组](validation/compare_sinkhorn_tilelang_training_seed1542_alternate_results.json)

## 6 GB 预算内还能省多少、怎么提速

**在当前稠密 W/G/M 配方下，单层每卡的常驻下限为 5.376 GB。** FP8 权重占 0.768 GB、BF16 梯度占 1.536 GB、FP32 动量占 3.072 GB。以下均按每卡 300 万行 × 256 维、十进制 GB 计算。当前 6 GB 内最快方案的峰值为 5.822500 GB，其中更新新增 446.500 MB，约占峰值的 7.7%。已有四卡实测把核内重算的块从 131,072 行减到 65,536 行，再省 201.327 MB，更新 P50 却从 61.68 增至 69.09 ms。若目标是同时省显存和时间，优先改最终写回。

### 从三个同时存活的 FP32 块入手

最后一个循环先重建本块 A，调用官方 `finalize` 分配本块最终方向，再调用 `weight.float()` 分配本块 FP32 权重。直到写完权重，外层循环才释放 A。131,072 行的一块为 `131072 × 256 × 4 = 134,217,728` 字节。以下用四卡训练 JSON 的 `update_extra_bytes` 同这三个分配对账，MB 取十进制。

| 核内重算每块行数 | 更新新增实测 | 三个 FP32 块的大小 | 两者之差 |
| ---: | ---: | ---: | ---: |
| 65,536 | 245.173 MB | 201.327 MB | 43.847 MB |
| 131,072 | 446.500 MB | 402.653 MB | 43.847 MB |

两个块大小的峰值差与三个块的大小差逐字节相等。余量包含行缩放、掩码、核输出、其他工作区和分配粒度。现有训练数据记录整个更新的峰值。[写回调用和临时量的作用域](validation/benchmark_sinkhorn_tilelang_memory.py) · [65,536 行原始数据](validation/compare_sinkhorn_tilelang_training_alternate_results.json) · [131,072 行原始数据](validation/compare_sinkhorn_tilelang_training_results.json)

1. **先缩短 A 的存活时间。** 在外层完成本块的 `finalize` 就释放 A，然后再分配 FP32 权重。这个改动只调整张量生命周期。若同一设备流复用刚释放的空间、且峰值仍由写回决定，131,072 行方案按现有数据估算可从 **5.823 降到约 5.688 GB**，节省一块约 134 MB。更新的读写次数基本相同，时间收益需单独测量。
2. **同时争取提速的是融合最后一次归一化和 FP8 写回。** 让一个核按行读取 G、M、W，在片上依次完成 A 重建、官方最后一轮行归一化、权重更新、饱和及 FP8 舍入，直接写回 W。以当前 eager 调用端逐项数张量读写，重建、归一化和写回约涉及 64 字节/元素；融合后的主要输入输出为读 G、M、W 和写 W，合计 8 字节/元素。按全分片算，差额约 **43.0 GB/卡/步**。这是张量接口的逻辑读写量估算，缓存、库内核及实测 HBM 带宽会影响实际节时。融合后，初始化阶段仍会分配一个 FP32 方向块，届时应重新定位峰值。
3. **根据分段耗时再改五轮迭代。** 现有代码每轮读 G 与 M 共 6 字节/元素，官方每轮读 A 为 4 字节/元素。五轮合计多读约 **7.68 GB/卡/步**。当前核还逐行写出一个调用端未消费的 FP32 行范数，每卡缓冲为 12 MB，五轮累计写 60 MB，可一并裁掉。候选优化应分别测动量与阈值、五轮归一化含归约、最终写回，再用完整更新计时验证。已有两档块大小的五轮中段调用相同，整段更新 P50 却相差 7.41 ms；仅凭这个差值无法分配各阶段对原先约 9 ms 开销的贡献。

四卡 128 步中，每步通过阈值的行数从 330 行增长到最多 1,262 行，物理表共有 1,200 万行，第 128 步仅占 0.0105%。如果线上同样稀疏，可在动量更新、全局阈值确定后，仅对保留行做五轮归一化。动量会跨步保留，只按当步查表 ID 筛行会漏掉有历史动量的行。这个方向应先统计目标训练中各卡的阈值通过率和尾部负载，再比较压紧、散回、列归约顺序变化的成本。当前小模型的访问密度仅代表上述合成数据。

这些是基于四卡记录与源码推导的下一版优化空间。9 ms 对应一个训练步内更新一个 Engram 层一次。小幅生命周期调整与融合核都需要在同一组卡上复测更新峰值与 P50/P95，再对照官方的 FP8 编码、FP32 动量、掩码及多步 loss；融合核尤其要核对舍入边界的数值。

## 从 6 GB 内最快方案继续优化

此前多步训练的起点是每块 131,072 行的核内重算。一次训练步更新一张表，更新中位耗时 61.68 ms，官方核·不卸载为 52.57 ms。本轮保留五轮全表行列归一化以及每轮的跨卡列归约。即使每一行都有梯度，也能执行相同的核。两项改动都利用同一行的数据已经在片上的机会。[昇腾核实现](validation/sinkhorn_tilelang_recompute.py)

| 方案 | 与上一种方案相比，设备上少做了什么 | 需核对的数值行为 |
| --- | --- | --- |
| 融合最终写回 | 一次读入本地 BF16 梯度、更新后的 FP32 动量和 FP8 权重，在片上重建方向、做最后一次行归一化、更新并饱和舍入，直接写回 FP8 权重。省去分块生成的多个 FP32 中间张量和逐块发射写回算子。 | 权重舍入、饱和、正负零及运行时学习率 |
| 再融合同步前的动量与行范数计算 | 在更新动量的核里直接生成每行的范数，只向 HBM 写回动量和一个 FP32 行统计量，省去初始化阶段的 FP32 方向块。 | 范数的 FP32 求和顺序可能影响刚好位于全局阈值附近的行 |

两项改动都按本地分片的实际有效行数运行。优化器接口接收表的分片进程组、全局有效行数和当前学习率，阈值归约及五次列归约都在该组内完成。某列的全局平方和为零时将列系数置零，避免连续除以极小的 ε 后生成无穷值。边界对照在独立的两个双卡组上运行，包含不等长分片、尾块、空分片、全零列、阈值附近的行和 FP8 饱和。零列用同样处理零列的官方核调用端作为对照。[更新入口](validation/sinkhorn_tilelang_update.py) · [边界对照](validation/check_sinkhorn_writeback.py)

训练复用 DeepSeek-V4.1 的模型代码。两层配置延续前次单表测试，六层配置在第 2 层和第 5 层各接一张表，主干宽 128，序列长 64。两张表的单卡分片均为 300 万行 × 256 维，每一步都读取各自反向传播产生的梯度。每张表有 2,048 个可寻址桶。另用稠密随机 BF16 梯度覆盖整表，每 313 行清零一行，同时比对所有权重编码、动量和掩码。计时起点是数据已在 HBM，终点是设备同步完成。正式训练接入时，本地梯度需已完成累积、跨副本汇总及所需的梯度裁剪，调度器提供当前学习率，检查点按表的所有者保存 FP8 权重和 FP32 动量。当前模型对照使用自定义查表及训练循环，正式 FSDPTurbo 的分片、流水并行和断点续训需要在实际训练入口验证。[模型对照脚本](validation/compare_sinkhorn_tilelang_training.py) · [稠密对照脚本](validation/benchmark_sinkhorn_tilelang_memory.py)

### 四卡满尺寸稠密更新

以下两表中，核内重算（`fused_recompute`）在五轮迭代中重建方向；仅融合写回（`fused_writeback`）再合并最终归一化与 FP8 写回；双融合·不卸载（`fused_prepare_writeback`）还合并了动量更新与初始行范数计算。三者都与官方核·不卸载（`baseline`）比较，`baseline_repeat` 是同方案的末尾复测。

每张卡更新一张表的 300 万行分片。下表单位为毫秒，峰值为单卡十进制 GB。完整更新取 30 个样本的最慢卡，分段 P50 取另外 10 次更新中各阶段的最慢卡，各列独立取中位数。所有输入已在 HBM。

| 方案 | 更新 P50 / P95 | 准备与阈值 P50 | 五轮归一化含通信 P50 | 最终写回 P50 | 张量峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 官方核·不卸载 | 52.74 / 53.12 | 6.39 | 32.41 | 13.66 | 14.650 GB |
| 核内重算（不卸载） | 62.64 / 64.60 | 10.40 | 33.56 | 17.53 | 5.823 GB |
| 仅融合写回（不卸载） | 48.10 / 49.93 | 11.21 | 33.68 | 2.75 | 5.540 GB |
| 双融合·不卸载 | **39.79 / 40.37** | **3.54** | 33.54 | 2.76 | **5.420 GB** |

相对核内重算，双融合·不卸载的完整更新缩短 22.86 ms，较同场官方核·不卸载快 12.96 ms。分段计时把第一项收益定位在最终写回，第二项收益定位在动量准备。四条路径都保留六次跨卡求和。仅融合写回和双融合·不卸载各自与官方核·不卸载逐一比较了 30.72 亿个 FP8 权重编码、等量 FP32 动量和 1,200 万行掩码，差异均为零。两个分片组的边界测试也均无差异，包括有意构造的阈值附近输入。这些结果覆盖本次实测的输入和配方。[稠密计时及全表对照](validation/sinkhorn_dense_writeback_results.json) · [边界测试记录](validation/sinkhorn_writeback_edge_results.json)

### 收益带进模型训练后有多少

四卡用相同的初始权重、合成训练序列和验证集从头重跑每个方案，本轮种子为 1541。单表配置每种跑 128 步，双表配置每种跑 48 步。两种配置都跳过前 8 步后取中位数，每步取最慢卡。表内是毫秒；双表更新列计入本步两张表的顺序更新。完整训练步另含查表、前反向、梯度汇总和主干 AdamW。

| 方案 | 两层、单表更新 P50 | 单表训练整步 P50 | 六层、双表更新合计 P50 | 双表训练整步 P50 |
| --- | ---: | ---: | ---: | ---: |
| 官方核·不卸载 | 52.54 | 128.06 | 104.60 | 318.23 |
| 核内重算（不卸载） | 61.58 | 134.39 | 117.95 | 332.65 |
| 仅融合写回（不卸载） | 47.02 | 121.14 | 88.98 | 313.23 |
| 双融合·不卸载 | **39.49** | **116.90** | **78.70** | **309.68** |
| 官方核·不卸载（末尾复测） | 52.56 | 129.43 | 104.66 | 324.94 |

单表训练中，双融合·不卸载相对核内重算共节省 **22.09 ms/步的表更新**，较开头官方核·不卸载快 13.05 ms。整步较此前方案快 17.50 ms，较开头官方核·不卸载快 11.17 ms。六层双表更新较此前方案快 **39.25 ms/步**，整步快 **22.96 ms/步**。与首尾两次官方核·不卸载比，双表更新快 25.90–25.95 ms，整步快 8.55–15.26 ms。两次官方核·不卸载的双表更新 P50 相差约 0.05 ms，整步 P50 相差 6.71 ms，外推整步收益时应计入主干与调度波动。[单表逐步结果](validation/sinkhorn_training_writeback_results.json) · [双表逐步结果](validation/sinkhorn_multilayer_writeback_results.json)

单表验证 loss 从 4.642458 降到 1.994603，双表从 4.601566 降到 0.941314。仅融合写回和双融合·不卸载均逐步对齐官方核·不卸载，128 或 48 个训练 loss、含初始点的 17 或 7 个验证 loss 最大绝对差均为零。每一步还核对每张表的 2,048 个可寻址行，FP8 编码、FP32 动量、阈值掩码均一致，其余行意外通过阈值的数量为零。

双融合·不卸载的单表 Engram 张量峰值为 **5.420 GB/卡**，包含常驻 W/G/M 共 5.376 GB，新增工作区约 43.85 MB。六层模型同卡保存两张表，两表常驻量为 10.752 GB，顺序更新时工作区最多新增 46.85 MB，两表合计 **10.799 GB/卡**。6 GB 若是整网所有 Engram 层合计预算，就要按每卡实际持有的表和分片重新核算。这里统计张量分配，主干、通信库自有缓冲和分配器保留空间另计。10T 训练的进程组大小、跨节点时延以及与流水线的重叠程度将决定能兑现的整步收益。

## 复现

将上文两个固定提交分别检出到 `ref/TileKernels` 与 `ref/FSDPTurbo-sinkhorn`。也可用 `TILEKERNELS_ROOT` 指定官方源码位置。按同事分支文档编译 DDR 主机助手，使用带 torch_npu 与 Triton Ascend 的环境。在本机按卡池规则取得对应租约后运行 NPU 命令，并在使用完毕后归还租约。算子脚本写一个 CSV，训练脚本为每个 rank 写一个 CSV，仓内数据合并了相应的运行记录。[主机助手编译方法](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/docs/zh/features/engram_sinkhorn.md)

```bash
export PYTHONPATH="$PWD/ref/FSDPTurbo-sinkhorn"
export TILEKERNELS_ROOT="$PWD/ref/TileKernels"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 GLOO_SOCKET_IFNAME=lo

python validation/compare_deepseek_sinkhorn.py --device cpu --csv /tmp/cases-cpu.csv
torchrun --standalone --nproc-per-node=2 validation/compare_sinkhorn_training.py \
  --backend eager --reference deepseek-cpu --steps 32 --csv /tmp/training-cpu.csv

npu-run run --cards 2 -- torchrun --standalone --nproc-per-node=2 \
  validation/compare_sinkhorn_training.py --backend ddr --reference deepseek-npu \
  --steps 32 --csv /tmp/training-npu.csv
npu-run run --cards 1 -- python validation/compare_deepseek_sinkhorn.py \
  --device npu --csv /tmp/cases-npu.csv
```

复现官方昇腾核基准和全 HBM 探索时，使用能编译昇腾后端的 TileLang 环境，并将官方源码加入 `PYTHONPATH`。以下两条命令分别对应四卡官方基准和双卡显存探索，按各自卡数取得租约后执行。

```bash
export PYTHONPATH="$PWD/ref/TileKernels:${PYTHONPATH:-}"
export TILELANG_DEFAULT_TARGET=ascend
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

npu-run run --cards 4 -- torchrun --standalone --nproc-per-node=4 \
  validation/benchmark_sinkhorn_tilelang.py --output /tmp/sinkhorn-tilelang.json
npu-run run --cards 2 -- torchrun --standalone --nproc-per-node=2 \
  validation/benchmark_sinkhorn_tilelang_memory.py --chunk-rows 65536 131072 \
  --output /tmp/sinkhorn-tilelang-memory.json
```

在同一昇腾 TileLang 环境中，加入两层模型所用的 FSDPTurbo 代码，运行四卡连续训练对照。以下命令运行种子 1541 的第一组块大小，任务结束时自动释放卡。复现另一组时加 `--alternate-chunks`，复现另一个初始化时加 `--seed 1542`，为每组指定独立的输出文件。

```bash
export PYTHONPATH="$PWD/ref/FSDPTurbo-sinkhorn:$PWD/ref/TileKernels:${PYTHONPATH:-}"
unset TORCH_DEVICE_BACKEND_AUTOLOAD
npu-run submit 4 --minutes 17 -- torchrun --standalone --nproc-per-node=4 \
  validation/compare_sinkhorn_tilelang_training.py --rows 3000000 --steps 128 \
  --warmup 8 --eval-every 8 --output /tmp/sinkhorn-four-card-training.json
```

取得四卡租约后，可用同一环境复现本轮融合写回。单独的 10 次分段计时用 NPU 事件记录准备、五轮迭代和写回，30 次主计时使用完整更新前后的设备同步。

```bash
torchrun --standalone --nproc-per-node=4 validation/check_sinkhorn_writeback.py \
  --output /tmp/sinkhorn-writeback-edge.json
torchrun --standalone --nproc-per-node=4 validation/benchmark_sinkhorn_tilelang_memory.py \
  --rows 3000000 --chunk-rows 131072 --native-bf16 --phase-samples 10 \
  --modes fused_recompute fused_writeback fused_prepare_writeback --output /tmp/sinkhorn-writeback-dense.json
torchrun --standalone --nproc-per-node=4 validation/compare_sinkhorn_tilelang_training.py \
  --writeback --steps 128 --output /tmp/sinkhorn-writeback-training.json
torchrun --standalone --nproc-per-node=4 validation/compare_sinkhorn_tilelang_training.py \
  --writeback --multilayer --steps 48 --output /tmp/sinkhorn-writeback-multilayer.json
```
