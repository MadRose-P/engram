# 10T 模型的 Engram 表有多大？DeepSeek 如何做列归一化？

截至 2026-12-12，DeepSeek 已发布的 V4.1-Flash 可以从模型配置直接数出 **196,613,849,600 个 Engram 查表参数**。在核查的 DeepSeek 技术报告、模型发布目录和 TileKernels 源码中，未找到已训练的 10T 模型对应的官方表形状。**第三方确实公开过“10T 主干配 3.4398T Engram”的配置**，作者在代码中明确将其标为合成架构。对本项目，更贴近现有模型的容量估算是沿用 Flash 的参数分配比例。这样，**含 Engram 共 10T** 对应约 **2.62T** 表参数，**仅主干 10T** 对应约 **3.55T** 表参数。[DeepSeek 模型目录](https://huggingface.co/deepseek-ai/models) · [Flash 技术报告第 2 节](https://arxiv.org/html/2609.19969v1#S2) · [第三方 10T 配置及其假设](https://github.com/GuangyuZhu04/supernode_simulation/blob/97a47fb7987efabdbfcd1c902dd7f6a31a571a47/supernode_sim/case_studies/v41_fp4/architecture.py#L73)

## 1. 从公开模型推到 10T

下文 B 表示十亿个参数，T 表示万亿个参数，TB 表示十进制万亿字节。这里的 10T 指参数量。如果项目里的 10T 指**训练 token 数**，还需要另给模型架构才能计算表大小。同一张表可以在不同数量的 token 上训练，例如 V4.1-Flash 的训练语料为 45T tokens。[Flash 训练设置](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)

| 公开模型 | 模型参数口径 | Engram 容量 | 表占比 |
| --- | --- | ---: | ---: |
| Engram-27B | 论文表 1 的总量 26.7B | 5.7B | 21.3% |
| Engram-40B | 论文表 1 的总量 39.5B | 18.5B | 46.8% |
| DeepSeek-V4.1-Flash | 报告分别列出主干 552B、Engram 约 196B，两项合计约 748B | 约 196B | 占两项合计的 26.2%，相当于主干的 35.5% |

27B 和 40B 共用同样规模的主干，后者专门扩大了记忆表，用来研究增加容量的效果。原论文还在约 5.7B、9.9B 两档模型上做了控制实验，发现把**稀疏参数预算**的约 20%～25% 分给 Engram 时验证 loss 最好。这里的稀疏预算定义为总参数减去每 token 激活参数，且该实验的总参数口径剔除了词嵌入和输出头。这一结论有明确的分母和实验范围，不能直接当成 10T 整模的最优占比。[Engram 论文表 1](https://arxiv.org/html/2601.07372v2#S4) · [稀疏预算与分配实验](https://arxiv.org/html/2601.07372v2#S3.SS1)

**Flash 的 196B 如何核实？** 打开发布配置中的 `text_config`，`engram_layer_ids` 是 `[1, 14]`，`engram_num_embeddings` 是 `[384006168, 384016682]`，`engram_head_dim` 是 256。前两个行数已经分别合并各层的哈希头。每层有三种 n-gram 阶数，每阶 8 个头，每头约 1600 万行，所以一层约有 3.84 亿行。数权重时直接用两层行数之和乘行宽即可。这里数的是由 Sinkhorn 更新的查表权重，Engram 的投影矩阵单独由 Muon 更新。[官方模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) · [模块设计](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2) · [各参数组的优化器](https://arxiv.org/html/2609.19969v1#S2.SS5)

$$
P_{\rm table}=(384{,}006{,}168+384{,}016{,}682)\times256
=196{,}613{,}849{,}600.
$$

**10T 的工程估算。** 固定 Flash 报告的近似比例，在下面前两种情形中均使用 552B 和 196B 这对同口径的报告值。最后一列假定继续采用 256 维，给出所有 Engram 层的合计行数。改变行宽或层间分配，就要重新计算每张逻辑表的形状。

| 10T 的定义 | 计算方法 | Engram 参数 | 全部表合计行数 |
| --- | --- | ---: | ---: |
| 主干和 Engram 合计 10T | 10T × 196 / (552 + 196) | **2.62T** | 约 102.4 亿行 |
| 主干自身 10T，再另配 Engram | 10T × 196 / 552 | **3.55T** | 约 138.7 亿行 |
| 第三方公开的 10T 主干仿真 | 作者显式设置表参数为 3,439,800,000,000，并均分给两张 256 维表 | **3.4398T** | 约 134.4 亿行 |

第三行回答“开源社区有没有人给出过具体数值”。该仓库的架构文件同时给出 `reported_backbone_params` 和 `ngram_params`，并说明按存储容量构造的表行数未经真实 checkpoint 验证。它适合当容量测试的另一组输入。若改为沿用原论文两个模型的**总量占比**，含表共 10T 的估算还会分别变为 2.13T、4.68T。这些差异来自架构选择，单凭总参数量无法定出唯一表形状。[第三方配置第 73–104 行](https://github.com/GuangyuZhu04/supernode_simulation/blob/97a47fb7987efabdbfcd1c902dd7f6a31a571a47/supernode_sim/case_studies/v41_fp4/architecture.py#L73) · [原论文表 1](https://arxiv.org/html/2601.07372v2#S4)

**换成我们要卸载的字节数。** 按当前 FSDPTurbo 路径，权重 W 和本步梯度 G 各按 FP8 的 1 字节计，动量 M 按 FP32 的 4 字节计。跨步持久保存 W、M 共 5 字节/参数，更新期间 W、G、M 同时存在共 6 字节/参数。[项目 DDR 工作区与张量规格](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/docs/zh/features/engram_sinkhorn.md)

| 表规模 | 仅 W | 跨步 W + M | 更新期间 W + G + M |
| --- | ---: | ---: | ---: |
| 已发布 Flash 的两张表，按配置精确计数 | 196.61 GB | 983.07 GB | 1.18 TB |
| 10T 含表，沿用 Flash 比例 | 2.62 TB | 13.10 TB | **15.72 TB** |
| 10T 仅指主干，沿用 Flash 比例 | 3.55 TB | 17.75 TB | **21.30 TB** |

这些数是全局唯一参数的一份逻辑数据量。实际部署另计副本、scale、填充、DDR/HBM 工作区和主干。我们的四卡测试合计为 1200 万行 × 256 = **3.072B 参数**。按 2.62T 情形，目标模型所有表相加约是这个用例的 **853 倍**。单卡实际要处理多少行，还取决于每张表放在哪个流水线阶段、行分片组有几张卡，以及优化器状态如何在副本间分摊。四卡结果能验证一个分片的计算、通信和写回；10T 的耗时需要目标拓扑与实际分片数据。[四卡测试报告](https://gitcode.com/sparse/FSDPTurbo/blob/bdf1ab024d877742c060c05b0b234e38bb73c644/reports/sinkhorn-fp8.md) · [官方分片说明](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3)

## 2. 官方发布了哪些 SinkhornMomentum 代码

以下采用 DeepSeek TileKernels 提交 `370fc7fc`。论文第 2.5 节给出从梯度到新权重的算法，第 3.1.3 节描述训练系统如何分片。源码给出 **3 个 PyTorch 参考函数**和 **4 个带 CUDA、昇腾 TileLang 后端的设备入口**。设备入口收到的是本设备上的张量，有明确的输入输出边界。整步调度可以据此复原。[论文算法 1](https://arxiv.org/html/2609.19969v1#S2.SS5) · [PyTorch 参考](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/torch/engram.py#L6) · [设备入口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L13)

| 一步中的顺序 | 官方函数或调用方 | 读入什么，产出什么 |
| --- | --- | --- |
| ① 动量和方向 | `engram_sinkhorn_momentum_update`，对应 PyTorch 的同名 `_ref` | 读梯度和旧动量，原位写新动量。开启 Nesterov 时返回 FP32 候选方向 A。设备入口支持 BF16/FP32 梯度和动量，展平后的元素数须为 128 的倍数。 |
| ② 屏蔽微小行 | 论文算法，调用方组织全表统计 | 求 A 的各行长度。将不超过全表平均行长 τ 倍的行屏蔽，得到本步基础矩阵 B。真实零行计入平均，分片填充应排除。 |
| ③ 行归一化、收集列统计 | `engram_sinkhorn_step`，对应 `engram_sinkhorn_step_ref` | 更新行缩放，返回归一化前的行范数与**各计算核的列平方和**。参考函数直接写入传入矩阵范围内的列平方和。 |
| ④ 合并列统计、更新列缩放 | `engram_sinkhorn_step_reduce` 做卡内求和；行分片组的汇总和列缩放由调用方组织 | 先得到本卡的每列平方和，再合并全表所有行，开方、加 ε，更新列缩放。③④ 按配方重复。 |
| ⑤ 得出方向、写回 | `engram_sinkhorn_finalize`，对应 `engram_sinkhorn_finalize_ref`；调用方写 W | 最后一轮按行归一化并乘传入的 α。取 α = √n 得方向 Δ。调用方再从 W 减去学习率与修正系数缩放后的 Δ，按目标精度写回。 |

论文预训练配方是 β = 0.95、τ = 0.001、ε = 10⁻²⁰、K = 11。因此调度顺序为 **5 次「行归一化 → 列归一化」，再做 1 次行归一化**。学习率写回取 Engram 组学习率乘 0.18，组学习率为基础学习率的 5 倍。这些属于训练配方；例如 `finalize` 自身只知道调用方传给它的 α。[训练超参数](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2) · [官方 finalize 测试](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tests/engram/test_engram_sinkhorn.py#L146)

## 3. 列归一化到底怎样完成

### 先看一张卡手上的数据

按行分片时，一张卡拿到若干完整 embedding 行，每行的 n 个特征都在本地。做行归一化只需本地读完整行。但“第 j 列”指**同一张逻辑表里，所有行的第 j 个特征**。假设表按行分到四卡，每张卡都能看到这个特征，却只能看到全列的一部分。为了让四卡得到与整表计算相同的分母，需要合并平方和。[论文第 3.1.3 节](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3)

官方实现保存一个基础矩阵 B，每行一个累计行缩放系数 $r_i$，每列一个累计列缩放系数 $c_j$。初始化时可将掩码后的矩阵作为 B，并让保留行的行系数和各列系数从 1 开始。任一轮用到的元素可还原为 $X_{ij}=r_i B_{ij}c_j$。举例说，把第 7 列除以 2，只需将 $c_7$ 除以 2，下一轮读取任意行的第 7 个元素时，公式自然会使用这个新值。这样多轮迭代可以省去反复把更新后的整张矩阵写回 HBM，但每轮仍要读取基础数据做统计。[官方 PyTorch 行更新](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/torch/engram.py#L39)

### 一轮“行 → 列”经过三个层次

**第一层，在每个昇腾向量核上，边做行归一化，边加列平方和。** 核先算当前行的长度 $h_i$，再更新该行缩放 $r'_i$。下面的 $V_{ij}$ 表示**本轮按行归一化之后**、尚未做列归一化的值。

$$
h_i=\sqrt{\sum_{q=1}^{n}(r_i B_{iq}c_q)^2},\qquad
r'_i=\frac{r_i}{h_i+\varepsilon},\qquad
V_{ij}=r'_i B_{ij}c_j.
$$

在昇腾的 `step` 核中，多个向量核分领行批次，每批最多 256 行。每个核在片上缓冲（UB）里保存长度为 n 的 FP32 累加向量。处理完一行，就将这行归一化后的 n 个值分别平方，累加到对应列。一个核处理完分给它的所有行，才把向量写入 `col_sumsq_partial[core_id, :]`。因此，“行归一化”和“为列归一化准备分母”共享一次读行。CUDA 路径按线程块生成同类部分和，包装层分配的部分和条数是 SM 数的 3 倍。[昇腾 step](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py#L90) · [CUDA step](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_cuda.py#L71) · [后端分发](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L70)

**第二层，在一张 NPU 上，把各核的部分和合成一份。** 对设备 d 负责的行集合 $I_d$，`step_reduce` 的结果为

$$
s_{d,j}=\sum_{i\in I_d}V_{ij}^2.
$$

它读入形状为「本卡部分和条数 × n」的数组，沿第一维求和，输出 n 个 FP32 数。昇腾实现按列块分工，在每个列块内按固定次序累加各核的结果。比如 n = 256 时列块宽度正好是 256，这个短归约只有一个列块；前面扫描大量表行的 `step` 仍会使用多个向量核。官方单测用 `col_sumsq_partial.sum(0)` 对照 `step_reduce`，可以直接看出归约的范围。[昇腾 step_reduce](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py#L184) · [设备内归约单测](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tests/engram/test_engram_sinkhorn.py#L136)

**第三层，合并各卡的平方和，再更新列系数。** 这是从整表公式得到的分布式调度，也是本项目能在代码中核对的通信步骤。把同一逻辑表的各个唯一行分片放进一个组，让每卡用 `AllReduce(SUM)` 贡献一个 n 维向量并收到相同的全表结果。此时才能对每一列开方、加 ε，并把旧列系数再除以这个分母。重复副本不能重复贡献，持有零个有效行的成员应贡献零向量。

$$
s_j=\sum_d s_{d,j},\qquad
c'_j=\frac{c_j}{\sqrt{s_j}+\varepsilon},\qquad
X'_{ij}=r'_i B_{ij}c'_j.
$$

$c_j$ 是累积缩放，当前的 $V_{ij}$ 已经含旧 $c_j$，所以新分母要继续乘到已有缩放上。如果某列在整张掩码表上全为零，数学上该列始终为零；本项目的整表参考将对应系数固定为零，以防多次除以 ε 后累计系数溢出。DeepSeek 公开的四个设备入口里，`step_reduce` 只完成第二层。论文确认按行分片，却没有在这些入口中给出跨进程通信的调用代码。我们采用的 FSDPTurbo 路径能看到 `_sum_shards_(cols, group)`，之后才开方、加 ε、取倒数。该路径会逐轮修改方向缓冲，因此这里保存的是本轮的倒数，不能将其与官方表示中的累计 $c'_j$ 混用。[官方设备接口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L111) · [本项目整表参考](validation/deepseek_sinkhorn_reference.py) · [FSDPTurbo 跨卡列归约](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/ddr.py#L240)

### 两张卡、三行数据，手算一次

假设本轮行归一化刚结束，卡 0 持有一行 $(0.6,0.8)$，卡 1 持有两行 $(0.8,-0.6)$ 和 $(0,1)$。这三行各自的 L2 长度都是 1。以下忽略 ε，只看同一列如何跨卡归一化。

| 本轮数据 | 第 1 列 | 第 2 列 |
| --- | ---: | ---: |
| 卡 0 局部平方和 | 0.36 | 0.64 |
| 卡 1 局部平方和，两行相加 | 0.64 + 0 = 0.64 | 0.36 + 1 = 1.36 |
| AllReduce 后两卡拿到的平方和 | 1 | 2 |
| 各卡共同使用的列分母 | 1 | √2 |

于是三行分别变为 $(0.6,0.8/\sqrt{2})$、$(0.8,-0.6/\sqrt{2})$、$(0,1/\sqrt{2})$。第 2 列新平方和为 $(0.64+0.36+1)/2=1$。如果两张卡各除以自己的局部列长度，这一列在每张卡上的平方和都会变成 1，整列的平方和就变成 2。若先在各卡开方再相加，求出来的是 $\sqrt{0.64}+\sqrt{1.36}$，同样得不到全表分母 $\sqrt{2}$。这也是通信应放在“平方之后、开方之前”的原因。

### 表长到万亿参数，对这一步意味着什么

行宽固定为 256 时，一张逻辑表的**每一轮列归约**，每卡提交 **256 × 4 字节 = 1 KiB** 的 FP32 统计向量。论文 K = 11 对应 5 次这样的归约，另需全表行阈值统计。1 KiB 是单次逻辑向量大小，实际链路流量和等待时间取决于组大小、集合通信算法和拓扑。表行变多时，卡内扫描、DDR/HBM 搬运及临时空间仍会增长。两层表即便同宽，也要各算各自的列分母。[官方训练系统](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3) · [FSDPTurbo 分片更新](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/ddr.py#L240)

## 4. 官方版本做到哪里，我们的卸载解决什么

在后续[四种方案](README.md#四种方案)中，官方核·不卸载和官方核·卸载都使用这里的四类设备核。卸载由本项目调用端完成。下表所述同事版 FP8 全 DDR 则将梯度也存放在主机，属于更早的独立实现。

| 工程问题 | 从公开材料可以确认的结论 |
| --- | --- |
| 官方核怎样搬数据？ | 昇腾 `step` 从设备张量分行读入核内 UB，在片上累加后写回设备张量。这里的 `T.copy` 执行设备内搬运。四个入口没有主机 DDR 权重、主机动量、跨总线传输或更新后写回主机的接口。论文另有推理时从主机预取的路径，以及 RL rollout 将表驻留 GPU 的配置，两者各有使用场景。[昇腾实现](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py#L106) · [Flash 模块设计](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2) · [训练与 rollout](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3) |
| 官方支持什么规格、多少张卡？ | 当前昇腾行核的行数是动态维度，行宽须是 128 的倍数，256 和 768 满足这个对齐条件，168 不能直接传入。官方行迭代单测列出的最大行数为 100,001，这是测试取值。接口查询的向量核个数只描述单芯片内部并行。所查官方发布未给出 Engram 优化器的最大分片卡数、最大可训练表或 10T 端到端验收结果。[行核约束](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py#L90) · [测试形状](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tests/engram/test_engram_sinkhorn.py#L98) |
| 我们已有的实现和证据是什么？ | 同事版 FP8 全 DDR 将 W/G/M 放在页锁定主机 DDR，CPU 与 NPU 分担方向计算，NPU 做列统计，组内归约后将新权重和动量写回 DDR。工作区仍在 HBM 保存本地分片的 FP32 方向等缓冲。它当前要求 256 维、β = 0.9、每个工作区的本地最大行数 × 256 小于 2³¹，扩大表时须结合分片规划。仓内已有双卡、两层、32 步与官方 PyTorch 核心函数拼成的整表参考对照；这是局部数值正确性的证据。[工作区约束](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/ddr.py#L56) · [已有逐步精度验证](SINKHORN_OFFICIAL_VALIDATION.md) |

因此，对是否继续做算子开发，首先需要确定目标模型每层表的行数、行宽和分片组。官方核已经覆盖卡内行归一化与列统计，可以作为计算基线。本项目要回答的是，在目标分片布局下，主机卸载能否以可接受的 DDR、HBM 和单步耗时完成跨卡更新。这个结论仍需覆盖目标分片与通信拓扑的测量。

## 5. 用官方核训练 10T 模型，需要多少张 950DT？

**官方算法允许把表按行分到更多设备，公开实现足以估算每个分片需要的 HBM。10T 整模能跑通、能达到什么吞吐，目前仍缺少端到端验证。** Flash 论文描述了训练系统怎样把表按行拆分、把优化器状态在副本间进一步拆分，以及怎样把梯度发回负责更新的设备。要在 950DT 集群上重现这一过程，训练框架需要接好查表通信、梯度路由和全表归约。公开的四个 Sinkhorn 核负责其中的设备内计算。[论文第 3.1.3 节](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3) · [官方设备接口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py)

### 单看 Engram 更新

2026-12-14 在本机执行 `npu-smi info`，8 个 `Ascend950DT` 设备的 `HBM-Usage(MB)` 总量均为 98,304。下文一张按一个这样的设备计，总容量按 **96 GiB** 换算。另设一个每卡能给所列张量 **72 GiB** 的情形，便于按实际预算重算。

假设沿用论文的 FP8 表权重 W（1 字节），调用动量核时选 BF16 梯度 G（2 字节）和 FP32 动量 M（4 字节）。动量核另外分配 FP32 基础矩阵 A（4 字节），`finalize` 默认再分配同形状的 FP32 输出 Δ（4 字节）。若梯度保留到权重写回且两张表同时更新，五个大张量同时占 **15 字节/表参数**。若动量核完成后即可释放梯度，则动量阶段占 11 字节，最终归一化阶段占 13 字节，两阶段峰值降到 **13 字节/表参数**。两种调度均假设每个张量只有一份、每个分片均匀放置，掩码通过行系数处理。表中的容量仅计这些大张量，行统计、量化 scale、通信缓冲和分配器开销另计。第 1 节的 6 字节是本项目 DDR 中 W/G/M 的数据量。[论文的 FP8 存储口径](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3) · [动量核分配 A](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L37) · [finalize 分配输出](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L148)

| 10T 口径 | Engram 更新调度 | 大张量合计 | 每卡 96 GiB 的卡数下界 | 每卡 72 GiB 的卡数下界 |
| --- | --- | ---: | ---: | ---: |
| 含表共 10T | 保留梯度，15 字节 | 39.30 TB | 382 | 509 |
| 含表共 10T | 提前释放梯度，13 字节 | 34.06 TB | 331 | 441 |
| 主干 10T，另加表 | 保留梯度，15 字节 | 53.26 TB | 517 | 689 |
| 主干 10T，另加表 | 提前释放梯度，13 字节 | 46.16 TB | 448 | 598 |

例如第一行，表参数取未舍入的 $10^{13}\times196/748$，乘 15 得约 39.305 万亿字节。除以每卡 $72\times2^{30}$ 字节再向上取整，得到 **509 张**。实际放置要按每个流水线阶段分别向上取整。若两张表错峰共用工作区、或查表权重有多个副本，需按各阶段同时存活的张量重算。

### 把主干也放进预算

以保留 Engram 梯度的调度为例，假设主干每个参数预算 **8 字节**（举例取 BF16 权重 2、BF16 梯度 2、一份 FP32 状态 4），所有大张量均匀分片，每卡有 72 GiB 可用于这些张量。这个假设可以替换为实际各参数组的预算。Flash 的主干涉及多种优化器，额外主权重、优化器临时矩阵、激活和通信的峰值要按训练配置核算。[论文的优化器分组](https://arxiv.org/html/2609.19969v1#S2.SS5)

| 10T 口径 | 主干参数 | 主干预算 + Engram 大张量 | 每卡 72 GiB 的整模容量下界 |
| --- | ---: | ---: | ---: |
| 含表共 10T | 约 7.38T | 59.04 + 39.30 ≈ 98.34 TB | **1,273 张** |
| 主干 10T，另加表 | 10T | 80.00 + 53.26 ≈ 133.26 TB | **1,724 张** |

这两个数回答的是“在给定精度、张量生命周期和单卡预算下，至少要多少 HBM”。判断一个实际集群能否训练，还需要最重流水线阶段的显存峰值、目标行分片大小下的查表与更新实测，以及目标每步 token 数和可接受步时。文中已有的四卡结果覆盖 3.072B 个表参数，可作为小规模对照。[四卡测试规模和耗时](SINKHORN_LOCAL_VALIDATION.md)
