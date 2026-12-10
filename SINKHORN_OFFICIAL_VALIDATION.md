# SinkhornMomentum 与 DeepSeek 官方参考的数值对照

**同事版的 256 维 FP8 DDR 更新通过了独立的短程数值对照。** 参考侧直接执行 DeepSeek 公开的三个 PyTorch 函数，被测侧执行同事的双 NPU 分片实现。连续 32 步，两条训练轨迹的掩码、FP8 权重、训练 loss 和固定批次验证 loss 每一步都相同。舍入到 FP8 之前也比了更新方向，全程最大绝对误差为 **2.86 × 10⁻⁶**。这给出了比单看最终 loss 更具体的验收证据。[双卡逐步原始数据](validation/official_reference_training.csv)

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

DeepSeek 还发布了 CUDA 和昇腾的 TileLang 高性能子算子。其 `step_reduce` 汇总一张设备上的并行计算单元生成的局部列统计。跨卡通信、全表阈值、学习率及 FP8 DDR 写回仍需调用端接入。本机 CANN 为 9.2.1、PyTorch 为 2.10，且未安装 TileLang。该官方版本列出的要求是 CANN ≥9.3、PyTorch ≥2.13、TileLang ≥0.1.15。本次运行给出官方 **PyTorch 参考在 NPU 上**的数值对照。官方 **TileLang 核在同机的速度比**仍待在兼容环境、相同输入与计时边界下实测。[官方设备入口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py) · [依赖与硬件要求](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/README.md#requirements)

32 步实验回答相同 FP8 输入、相同配方时两份实现的数值一致性。10T 训练采用 FP8 后相对 BF16 的长期质量还需要代表性数据和梯度尺度。此前三个小模型种子中，单位 scale FP8 的第 32 步验证 loss 比 BF16 高 0.051～0.062，这条观察仍需单独评估。[此前 BF16 对照](SINKHORN_LOCAL_VALIDATION.md)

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
