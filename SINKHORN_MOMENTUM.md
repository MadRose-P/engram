# Engram 的 SinkhornMomentum：从一张梯度表算到新权重

本项目把**一张 Engram 记忆表的一次完整参数更新**作为算子边界。上游已经算出梯度，下游的下一次查表要能读到更新后的权重。数学规格采用 DeepSeek-V4.1-Flash 报告第 2.5 节 Algorithm 1，预训练超参数取自第 4.2.2 节。DeepSeek 的 TileKernels 提供若干计算这条公式的子算子。个人项目 moth-112m 提供直接写回参数的优化器，两份代码回答的问题不同。[Algorithm 1](https://arxiv.org/html/2609.19969v1#S2.SS5) · [预训练设置](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)

先读[从 Attention 到第 7 行](SINKHORN_WALKTHROUGH.md)可以把术语对上动作。本文第 1–3 节讲公式，第 4–5 节说明各实现的范围。当前四卡实验的更新实现见[双融合](SINKHORN_FUSED_IMPLEMENTATION.md)，正式写回用单位尺度 FP8。

## 1. 训练走到哪里才轮到这个算子

假设「长江 / 大桥」在某个哈希头上命中第 7 行。前向计算读出这行记忆向量，门控控制它对隐藏状态的贡献。反向传播得到损失对这行每个分量的偏导数。如果一句话或不同进程都读过第 7 行，多个梯度贡献要先在这行的持有者处归并。到这一步，已经知道“当前预测对这行的哪些数字敏感”。优化器接下来决定每个数字沿哪个方向、走多远，最后把新值写回同一行。[FSDPTurbo 的 Engram 反向](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/host_offload_engram.py)

### 句子的位置、记忆表的行、向量的列

假设把「南京 / 长江 / 大桥」切成三个 token，从 1 开始数。只看一个 Engram 层的一个二元哈希头，假设每个哈希地址取一行，行号和权重取值都是举例。

| 输入中的位置 | 在这个位置结束的二元组 | 假设得到的表行号 | 该位置取出的记忆向量 |
| --- | --- | --- | --- |
| 2，「长江」 | 南京 / 长江 | 12 | $(0.60, 0.10)$ |
| 3，「大桥」 | 长江 / 大桥 | 7 | $(0.30, -0.80)$ |

**表项**就是可以凭行号读出的一条记忆。第 7 行是一个表项，整行存一个向量。再看「我们 / 走过 / 长江 / 大桥」，这次「大桥」在位置 4，同一个头仍会给「长江 / 大桥」算出行号 7。这样两个位置共享同一组参数。不同二元组也可能因为哈希碰撞而共享一行。[带教分支按位置生成哈希行号的实现](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/engram.py)

**特征**在这里指向量的一个坐标。如果给列从 1 编号，第 7 行第 2 列就是数值 $-0.80$。它是一个能被梯度改变的标量参数。训练时投影层会组合这些坐标，算法并没有预先规定第 1 列叫「地名」、第 2 列叫「桥梁」。示例每行只有两个数，早期小模型每行 32 个数，六层 PTB 实测每行 256 个数。一次查表的输出可以按句子位置排列，而长期保存的权重表按哈希行号排列。

$W_t$ 表示第 $t$ 次优化器更新开始时，这一整张 Engram 表的权重。$t$ 数训练步，$i$ 数表行，$j$ 数向量坐标。$W_t[i,j]$ 是一个参数，$W_t[i,:]$ 是第 $i$ 行的全部参数，$W_{t+1}$ 是本次写回后的表。

| 角色 | 含义与形状 | 这一步之后 |
| --- | --- | --- |
| 输入兼输出 $W_t$ | 一张 Engram 表，形状 $m\times n$。$m$ 行代表可查的表项，$n$ 列代表每个记忆向量的特征。早期小模型是 $2048\times32$ | 写回 $W_{t+1}$，下次前向查它 |
| 输入 $G_t$ | 损失对同一张表的梯度，与 $W_t$ 同形。在带教分支里可以按“行号 + 行向量”稀疏传入。重复行先求和；如有训练副本或全局裁剪，须在提交更新前完成梯度同步或裁剪 | 本步消费 |
| 输入兼输出 $M_{t-1}$ | 每个参数一个历史动量，与表同形。第一次更新可从全零开始，之后每步传入上次的结果 | 保存 $M_t$，下步优化时读取 |
| 标量输入 | 动量系数 $\beta$、该 Engram 参数组本步学习率 $\eta_t$、学习率修正 $\gamma$、迭代次数 $K$、掩码阈值 $\tau$ 和稳定项 $\varepsilon$ | 控制本步算法 |
| 可选观测量 | $\Delta_t$ 是归一化后的方向矩阵，$D_t=\gamma\eta_t\Delta_t$ 是实际要从表中减去的逐元素改变量 | 对拍时可以查看，训练只需要新表和新动量持久化 |

这里的“更新长度”要指定量纲。对一个元素，它是 $|D_{ij}|$。对一整行，它是 $\lVert D_{i,:}\rVert_2$。对于保留的非零行，当稳定项相对行范数可忽略时，最后的行归一化使这一行的更新长度约为 $\gamma\eta_t\sqrt n$，每个分量的均方根约为 $\gamma\eta_t$。同一行的各个特征仍能获得不同的大小和正负号。项目范围只选 Engram 表权重，其他参数组继续使用现有训练逻辑。[论文式 (7)](https://arxiv.org/html/2609.19969v1#S2.SS5) · [带教分支的更新入口](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/engram_optimizer.py)

## 2. 一次完整更新的公式

**第一步，累积动量，得到候选方向。** 对整表逐元素计算

$$
M_t=\beta M_{t-1}+(1-\beta)G_t,\qquad
A=\beta M_t+(1-\beta)G_t.
$$

$M_t$ 是跨步保存的状态。$A$ 是本步 Nesterov 更新方向，后面的行列运算都以它为起点。这里需要一份持久动量。Adam 使用的一阶矩和二阶矩在本算法中由这一份状态取代。

若本步没命中第 $i$ 行，$G_{t,i}=0$，代入两式得到 $A_i=\beta^2 M_{t-1,i}$。只要历史动量仍足够大，这行就能通过下一步的筛选。[三种方案](README.md#三种方案)都遵循这条规则。可对照[固定新梯度、改变历史动量的过筛对照](SINKHORN_RFC_HANDOFF.md#命中行非零梯度行和过筛行)。

**第二步，屏蔽几乎没有信号的行。** 先算每行长度，再算全表行长度的算术平均。

$$
\rho_i=\sqrt{\sum_{j=1}^n A_{ij}^2},\qquad
\bar\rho=\frac{1}{m}\sum_{i=1}^m\rho_i,\qquad
U^{(0)}_{ij}=A_{ij}\,\mathbf{1}[\rho_i>\tau\bar\rho].
$$

分母 $m$ 含零行，等于阈值的行也被屏蔽。算法用一行的长度判断这个表项在本步有没有足够强的更新信号，因为紧接着的第一次归一化要把这一整行除以它自己的长度。只要一行通过筛选，它的各个坐标就一起进入归一化，一个接近零的小坐标也可以随整行保留。

沿用第 7 行的例子。假设旧权重为 $(0.30,-0.80)$，用梯度和历史动量算出的候选方向为 $(3\times10^{-8},4\times10^{-8})$，长度是 $5\times10^{-8}$。假设全表平均行长度为 1，按论文的 $\tau=0.001$，这一行低于阈值 0.001。如果直接按行归一化，两个极小的数会放大到约 $(0.6,0.8)$。因此第二步把**本步候选更新的第 7 行**置为 $(0,0)$。之后每轮缩放这行都得到零，最后写回的是 $(0.30,-0.80)-(0,0)=(0.30,-0.80)$。下次查第 7 行仍能读到这条记忆。历史动量单独保存为第一步算出的 $M_t$，下次优化时继续使用。[论文 Algorithm 1，第 4–10、20 行](https://arxiv.org/html/2609.19969v1#S2.SS5)

**第三步，平衡不同行和不同特征的尺度。** 从 $U^{(0)}$ 出发，按 $k=1,\ldots,K$ 的顺序计算。每次都使用上一步的矩阵。

$$
U^{(k)}_{ij}=
\begin{cases}
\displaystyle\frac{U^{(k-1)}_{ij}}
{\sqrt{\sum_{q=1}^n (U^{(k-1)}_{iq})^2}+\varepsilon}, & k\text{ 为奇数，按行},\\[8pt]
\displaystyle\frac{U^{(k-1)}_{ij}}
{\sqrt{\sum_{p=1}^m (U^{(k-1)}_{pj})^2}+\varepsilon}, & k\text{ 为偶数，按列}.
\end{cases}
$$

按行时，同一行所有分量除以同一个正数，抑制异常大的行。按列时，同一特征在各行上的分量除以同一个正数，调整强弱悬殊的特征。一次列操作会改变刚调整过的行长度，所以两种操作要交替。它们保留非零元素的符号。$K=11$ 表示 **6 次按行、5 次按列**。最后一次按行，所以最后的行尺度最直接受控。有限步数、屏蔽行和零列都会影响列 RMS，验收时应逐元素对照公式，不能要求每列 RMS 严格等于 1。分母是**开根号后**加 $\varepsilon$。

**第四步，把方向换算成步长，写回权重。**

$$
\Delta_t=\sqrt n\, U^{(K)},\qquad
D_t=\gamma\eta_t\Delta_t,\qquad
W_{t+1}=W_t-D_t.
$$

RMS 等于向量的 L2 长度除以 $\sqrt n$。最后乘 $\sqrt n$ 使保留行的方向分量具有约为 1 的 RMS，再由学习率控制实际更新幅度。论文对这个参数组使用零权重衰减。预训练的取值为 $\beta=0.95,\ K=11,\ \tau=10^{-3},\ \varepsilon=10^{-20},\ \gamma=0.18$。论文给 Engram 参数组使用基础学习率的 5 倍。若调用者传入的 $\eta_t$ 已是该组学习率，算子只需要计算 $\gamma\eta_t$。[完整算法](https://arxiv.org/html/2609.19969v1#S2.SS5) · [超参数与参数组学习率](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)

### 同一行权重，乘和不乘会差多少

假设旧权重是 $(1,1,1,1)$，最后一轮归一化给这行算出的方向是 $u=(0.6,0.8,0,0)$。此时长度为 1 的是方向 $u$；权重还没改。固定有效学习率 $\alpha=\gamma\eta_t=0.01$，忽略存储舍入，只改变是否乘 $\sqrt n$。本例 $n=4$。

| 看哪个量 | 不乘，直接用 $u$ | 乘 $\sqrt{4}=2$，论文做法 |
| --- | --- | --- |
| 送去乘学习率的方向 | $(0.6,0.8,0,0)$ | $(1.2,1.6,0,0)$ |
| 从旧权重中减去的量 $D$ | $(0.006,0.008,0,0)$ | $(0.012,0.016,0,0)$ |
| 写回后的新权重 $W_{t+1}$ | $(0.994,0.992,1,1)$ | $(0.988,0.984,1,1)$ |
| 整行改变量的 L2 长度 | $0.01$ | $0.02$ |
| 四个坐标改变量的 RMS | $0.005$ | $0.01$ |

看第一个参数：两种算法都从 1 开始，一种往下走 0.006，另一种往下走 0.012。两个非零坐标的改变量始终保持 $3:4$。在同一张宽度固定的表上，乘 $\sqrt n$ 就是给整个方向乘一个固定倍数。

选择这个倍数的理由在于表宽。设一个保留行经过最后一次归一化后长度约为 1。不乘时，**整行改变量的 L2 长度**约为 $\alpha$，各坐标的 RMS 约为 $\alpha/\sqrt n$。乘上后，**各坐标改变量的 RMS** 约为 $\alpha$，整行长度约为 $\alpha\sqrt n$。例如行宽从 4 增至 256，在相同学习率 0.01 下，不乘时的 RMS 从 0.005 降至 0.000625；乘上后，两种宽度的 RMS 都约为 0.01。这个结论针对一行里所有坐标合起来的 RMS，单个坐标的实际改变量仍由方向决定。

## 3. 用一张三行两列的表走完一步

这里的第 1、2 行对应[入门例子](SINKHORN_WALKTHROUGH.md)中的第 7、12 行，其余零行只留一行。平均行长度因此改变，过筛结果不变。为看清减法，这里先算实数结果，不做 FP8 舍入。假设旧权重和当步梯度如下。旧动量全零，学习率取 $\eta_t=0.1$ 方便读数，其余采用论文值。表中的数字由标量公式计算，展示时四舍五入。

| 表行 | 旧权重 $W_t$ | 当步梯度 $G_t$ | 新动量 $M_t=0.05G_t$ | 候选方向 $A=0.0975G_t$ |
| --- | --- | --- | --- | --- |
| 1 | (1, −1) | (3, 4) | (0.15, 0.20) | (0.2925, 0.3900) |
| 2 | (0.5, 2) | (4, −1) | (0.20, −0.05) | (0.3900, −0.0975) |
| 3 | (4, 3) | (0, 0) | (0, 0) | (0, 0) |

三行的候选长度约为 0.487500、0.402003、0，平均值约 0.296501。屏蔽阈值约 0.0002965，因此第 3 行的本步更新为零。沿着第 1 行继续算，第一次按行除以 0.4875 得到 (0.6, 0.8)。第二次归一化需要第 2 行的数据，因为这一次的分母来自整列。

| 阶段 | 第 1 行 | 第 2 行 |
| --- | ---: | ---: |
| 第 1 次，按行 | (0.600000, 0.800000) | (0.970143, −0.242536) |
| 第 2 次，按列 | (0.525997, 0.956987) | (0.850487, −0.290129) |
| 第 11 次，按行结束 | (0.401133, 0.916020) | (0.919278, −0.393609) |
| 乘 $\sqrt 2$ 后的 $\Delta_t$ | (0.567288, 1.295448) | (1.300056, −0.556647) |
| 从旧表减去 $0.018\Delta_t$ 后的 **新权重** | **(0.989789, −1.023318)** | **(0.476599, 2.010020)** |

下一次前向如果查第 2 行，就会取到约 (0.476599, 2.010020)。下一次反向后的优化器还会读到已保存的动量 (0.20, −0.05)。这两个输出分别给前向计算和下一次优化使用。

## 4. 官方、个人和第三方实现怎么读

官方公开实现的范围、moth-112m 的公开使用记录，以及各版本如何计算跨卡列长度，见[官方来源与跨卡列归一化](SINKHORN_COLUMN_SHARDING.md)。

同事在 FSDPTurbo 中实现了行分片更新和 FP8 全 DDR 工作区，列平方和按 FP32 跨卡归约。与下面的 moth-112m 相比，两者在掩码分母、动量系数和 BF16 写回处均有区别。[同事分支四步公式与验证报告对照](SINKHORN_FSDPTURBO.md)

| 来源与本地版本 | 从哪里开始读 | 它覆盖的范围 |
| --- | --- | --- |
| DeepSeek TileKernels，源码快照 `370fc7fc` | [PyTorch 参考](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/torch/engram.py) · [四个子算子的入口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py) · [昇腾实现](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py) | 分别对照动量、单轮归一化、列统计和最后的方向。掩码口径、跨进程归约及最终权重写回要在完整更新里接起来。[官方固定版本](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram) |
| 用户指定的 moth-112m，`dc6641cf` | [optim.py 中的 SinkhornMomentum.step](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py) | 一次调用从梯度算到参数原地写回，适合按执行顺序跟读。下载的是所指源码文件。[作者固定版本](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py) |
| NVIDIA NeMo Emerging-Optimizers，`0e4fbc3b` | [sinkhorn_balance](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/0e4fbc3bef78ac8845e792561ca377df79be77d2/emerging_optimizers/orthogonalized_optimizers/sinkhorn_utils.py) · [含标量参考的测试](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/0e4fbc3bef78ac8845e792561ca377df79be77d2/tests/test_sinkhorn.py) | 输入 FP32 候选方向即可单独核对掩码、11 次迭代及 $\sqrt n$。内部用 FP32，返回值转换到输入 dtype。该函数覆盖 $A\to\Delta_t$，完整更新由调用方编排。[第三方固定版本](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/0e4fbc3bef78ac8845e792561ca377df79be77d2/emerging_optimizers/orthogonalized_optimizers/sinkhorn_utils.py) |

### DeepSeek 把耗带宽的工作拆在哪里

| 接口 | 读什么 | 得到什么 |
| --- | --- | --- |
| `engram_sinkhorn_momentum_update` | 梯度、旧动量、$\beta$、Nesterov 开关 | 就地写回新动量，返回 FP32 候选矩阵 $A$。官方入口支持 BF16/FP32 梯度与动量，展平元素数需为 128 的倍数。即使动量缓冲为 BF16，本步计算候选方向仍使用舍入前的 FP32 新动量。 |
| `engram_sinkhorn_step` | 基础矩阵 $A$，行缩放 $r$ 和列缩放 $c$ | 对隐含矩阵 $U_{ij}=r_i A_{ij} c_j$ 求行范数并更新 $r$，同时输出每行范数以及各计算块对每列平方和的贡献。 |
| `engram_sinkhorn_step_reduce` | 各计算块的列平方和 | 得到设备内每列的平方和。跨卡行分片还需在相应分片组内求和，再更新列缩放。 |
| `engram_sinkhorn_finalize` | 基础矩阵、行列缩放、$\varepsilon$ 和乘数 $\alpha$ | 完成最后一次按行归一化并乘 $\alpha$。令 $\alpha=\sqrt n$ 即得到 $\Delta_t$，调用方再用学习率减到权重上。若已用它做第 11 次行归一化，前面只应完成前 10 次。 |

这么拆可以在多轮迭代中保存 $m$ 个行系数和 $n$ 个列系数，避免每一轮把整张归一化矩阵再写一遍。屏蔽行可以用零行系数表示，仍需从**掩码之后**的矩阵统计用于列归一化的平方和。官方昇腾行归一化内核对特征宽度也有向量对齐要求。带教四卡配置的 256 维满足该处约束，上次冒烟测试的 32 维直接调用会触发形状断言。如用补列适配，最后的 $\sqrt n$ 仍按实际特征数计算。[昇腾内核](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py) · [DeepSeek 训练实现说明](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3)

### moth-112m 与论文的差异会改动哪些数

社区实现的逐步推导把 `step()` 的四个阶段写成公式，并用四行数据演示两种平均方式怎样决定同一条更新的去留。[moth-112m 四步公式对照](SINKHORN_MOTH_112M.md)

| 细节 | DeepSeek-V4.1 预训练规格 | moth-112m 所给文件 |
| --- | --- | --- |
| 动量与修正 | Nesterov，$\beta=0.95$，$\gamma=0.18$ | Nesterov，$\beta=0.95$，$\gamma=0.18$。`buf.lerp_(grad,1-β)` 得 $M_t$，`grad.lerp(buf,β)` 得 $A$ |
| 归一化 | $K=11$，$\varepsilon=10^{-20}$ | 构造器默认 $K=5$，$\varepsilon=10^{-8}$ |
| 微小行掩码 | $\tau=10^{-3}$，平均值包含所有行 | 默认 $\tau=0.1$，对 $\rho_i>0$ 的行取均值。全零时均值取零 |
| 精度与写回 | 数学式给出 $W_{t+1}$。物理存储决定最后舍入 | FP32 动量与中间方向，先把 $\Delta_t$ 转成参数 dtype 再执行 `p.add_`。用 BF16 权重时，需明确对拍是否采用这一舍入顺序 |
| 应用范围 | 原论文也更新 token embedding 和预测头。本项目只更新 Engram 表 | `build_optimizers` 把 token embedding、LM head、各层 Engram table 都加进该组，默认使用传入的同一个 lr |

**只改默认值仍不能使两份掩码相同。** 假设一张表有 1,000 行，其中两行的候选范数是 1 和 0.0001，其余都是零。把两个实现都设为 $\tau=0.001$。论文均值是 0.0010001，阈值为 0.0000010001，小行被保留。个人实现均值是 0.50005，阈值为 0.00050005，小行被屏蔽。此后列统计也会改变。阅读个人代码时优先看第 83–97 行，尤其是 `rho[nz].mean()`。[个人实现](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L83) · [论文算法](https://arxiv.org/html/2609.19969v1#S2.SS5)

## 5. 带教分支里，稀疏梯度如何接上完整更新

当前入口 `EngramOptimizer.step` 先更新主干，再把各张主机表的 `pending_sparse_grad()` 交给 ActiveRowAdam，最后标记该步完成。对本项目而言，后一段是完整更新的接入位置。输入是表的梯度，输出是更新后的 CPU 表分片和可供下一步、断点恢复使用的动量。现有 Adam 的两份矩和新动量具有不同的含义，保存和恢复时要能区分优化器状态。[训练器](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/training/trainer.py) · [Engram 优化器容器](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/engram_optimizer.py)

**本步查过的行、收到非零梯度的行、最终要更新的行是三个集合。** 对一行取 $G_t=0$，若旧动量非零，则 $M_t=\beta M_{t-1}$，$A=\beta^2 M_{t-1}$。它仍可能通过掩码、参与列统计并改变权重。反过来，本步有梯度的行也可能被掩码筛掉。如果只扫描本步 COO 里出现的行，就改变了论文的算法。用密集数学规格对拍时，缺失行按零梯度解释。单张表本步整体缺少梯度是否跳步，应与训练器的调用约定单独约定。个人实现对 `p.grad is None` 会跳过整张参数。

**按行分片后，同一张表的列统计跨卡。** 每个 rank 持有完整的特征列和一段行。行范数能在本地算。掩码均值需要各片的行范数总和与全表有效行数，每一轮按列归一化需要把各片的列平方和向量求和。以两张卡的同一列局部值分别为 3、4 为例，全列长度是 5，各卡应分别得到 0.6、0.8。如果各自在本地除以 3、4，就都会得到 1。对于 $K=11$，按公式直接分布式实现需要一次全表阈值统计和五轮全表列统计。每张表独立处理。重复的数据并行副本不能作为额外行计入分母，纯对齐填充也不应参与。带教分支支持多槽扩展，若人为扩展的槽是实际被读写的参数，应按确定的参数表边界纳入规格。[表分片与梯度处理](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/host_offload_engram.py)

**数值验收可以逐段定位。** 用相同旧表、梯度和旧动量，依次核对 $M_t$、$A$、掩码、第一轮列平方和、$\Delta_t$ 和写回的 $W_{t+1}$。至少覆盖两步，这样第二步的结果会暴露“动量未保存”或“仅更新本步命中行”的错误。全零、恰等于阈值、重复行、带历史动量的零梯度行，以及单卡整表与双卡分片还原结果，分别对应上述公式的一条边界。先用 FP32 对齐数学值，再规定 BF16 写回的舍入点和误差口径。上次冒烟训练的 loss 属于 ActiveRowAdam，评估新算法应使用 Sinkhorn 自身的参考更新结果。[官方子算子用例](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tests/engram/test_engram_sinkhorn.py) · [NVIDIA 归一化用例](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/0e4fbc3bef78ac8845e792561ca377df79be77d2/tests/test_sinkhorn.py)
