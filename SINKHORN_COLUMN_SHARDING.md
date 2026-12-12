# SinkhornMomentum 的官方源码、moth-112m 的使用记录与跨卡列归一化

关于 Flash 的真实表形状、10T 容量估算，以及昇腾从核内累加到跨卡列归约的逐步推导，见[官方实现与 10T 容量分析](SINKHORN_OFFICIAL_IMPLEMENTATION.md)。

## 1. DeepSeek 公开了哪部分代码

V4.1-Flash 技术报告第 2.5 节 Algorithm 1 给出完整数学更新，从梯度和历史动量一直到新权重。DeepSeek 的 `TileKernels` 仓库有官方 PyTorch 参考、CUDA 和昇腾子算子，以及逐个对照 PyTorch 的测试。本次核查模型发布目录、官方 Engram 仓库和 TileKernels 的公开源码时，未找到把全表掩码、全部行列迭代、跨进程通信和按学习率写回权重串成一次调用的官方训练优化器。在官方仓库里搜索时要找 `engram_sinkhorn`；`mhc/sinkhorn` 用在另一项前向计算。[论文 Algorithm 1](https://arxiv.org/html/2609.19969v1#S2.SS5) · [V4.1 发布目录](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/main) · [原始 Engram 仓库](https://github.com/deepseek-ai/Engram/tree/fb7f84a21f91223715394a33a1dc24bbfb7f788e) · [TileKernels 子算子测试](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tests/engram/test_engram_sinkhorn.py)

| 官方入口 | 输入到输出 |
| --- | --- |
| `engram_sinkhorn_momentum_update` | 用梯度更新动量，启用 Nesterov 时给出 FP32 候选方向。 |
| `engram_sinkhorn_step` | 利用当前行、列缩放更新行缩放，输出行范数及本设备各计算块的列平方和。 |
| `engram_sinkhorn_step_reduce` | 将本设备的多份列平方和合并为一个长度等于列数的向量。 |
| `engram_sinkhorn_finalize` | 执行最后一次行归一化并乘给定系数。取 $\sqrt n$ 可得到论文的方向 $\Delta_t$，权重减法由调用端执行。 |

论文第 3.1.3 节说明，实际训练按行切 Engram 表，在迭代过程中保存行、列缩放系数，并把行归一化和列统计的局部累加融合。若基础方向为 $A$，官方参考表示的当前元素是 $r_i A_{ij} c_j$。完成一次全表列归一化，在这种表示下相当于把已有列系数 $c_j$ 再除以当前全列长度加 $\varepsilon$。这个跨分片计算是由公式推导出的调用端职责；公开的 `step_reduce` 接口只接收本设备的局部张量。[论文训练基础设施说明](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3) · [官方 PyTorch 参考第 39–92 行](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/torch/engram.py#L39) · [官方子算子接口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L70)

## 2. moth-112m 有哪些公开使用记录

前面所读代码属于个人账号 `darioooooo0o/moth-112m`。模型和代码可公开访问，模型页标注 Apache-2.0。作者还发布了基础模型 `tiny-agent-112m`，说明在一张 Intel Arc Pro B70 上训练，并将 Sinkhorn 动量列入训练配置。这提供了作者自己使用该算法的记录。[moth 模型卡](https://huggingface.co/darioooooo0o/moth-112m) · [基础模型训练说明](https://huggingface.co/darioooooo0o/tiny-agent-112m)

2026 年 12 月 7 日核查时，Hugging Face 的 moth 模型页显示 0 个赞、最近一个月 45 次下载；讨论页没有列出公开讨论或 PR。模型卡关联的 GitHub 项目当时为 0 星、0 个 fork。下载衡量整个模型的访问，回答不了有没有人独立评测过具体的优化器设计。公开检索没有找到独立团队对该项目“只按非零行求均值”的改动做复现或消融，也没有找到 DeepSeek 对该改动的认可。它适合作为一个可以逐行阅读的个人实现，项目里的公式基线仍以论文为准。[模型页](https://huggingface.co/darioooooo0o/moth-112m) · [Hugging Face 讨论页](https://huggingface.co/darioooooo0o/moth-112m/discussions) · [对应 GitHub 项目](https://github.com/riceharvest/moth) · [被比较的固定版本源码](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L85)

## 3. 一张卡只持有部分行，列分母怎样算

每张卡有自己那些行的全部特征，因此一行的长度可以本地算。一列则横跨多个分片。设 $V$ 是当前一轮按行归一化之后的矩阵，$I_r$ 是第 $r$ 张卡拥有的有效行。对第 $j$ 列，每张卡先产生一个局部平方和，再在同一张逻辑表的行分片组里做 `all_reduce(SUM)`。这次通信操作让组内每张卡都拿到同一个求和结果。

$$
s_{rj}=\sum_{i\in I_r}V_{ij}^{2},\qquad
s_j=\sum_r s_{rj},\qquad
U_{ij}=\frac{V_{ij}}{\sqrt{s_j}+\varepsilon}.
$$

举例时只看一个特征列。假设 A 卡在这一列有一个非零值 0.3，B 卡有一个非零值 0.4。两卡在其他特征列上的值省略。为方便手算，以下忽略极小的稳定项。

| 这轮做什么 | A 卡 | B 卡 |
| --- | ---: | ---: |
| 收集本地平方和 | 0.09 | 0.16 |
| 跨卡求和，结果发给组内每张卡 | 0.25 | 0.25 |
| 开根号，得到全列长度 | 0.5 | 0.5 |
| 用共同分母更新本地值 | 0.3 ÷ 0.5 = 0.6 | 0.4 ÷ 0.5 = 0.8 |

更新后的整列长度为 $\sqrt{0.6^2+0.8^2}=1$。如果两张卡各自除以本地列长度，就会得到 $(1,1)$，全列长度变成 $\sqrt2$。如果先在各卡开根号再求和，会得到 0.7，也会改变结果。必须先合并平方和，然后开根号并加稳定项。

## 4. 几份代码在哪里完成这次归一化

| 实现 | 列分母的数据范围 | 多卡按行分片时，代码做到哪里？ |
| --- | --- | --- |
| DeepSeek TileKernels | 每个计算块产生各列的部分平方和，`step_reduce` 合并本卡计算块 | 提供设备内原语。把这些核用于行分片时，调用方还需跨行分片汇总平方和，并更新列系数。[设备内归约](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L111) |
| moth-112m | 偶数轮在传入矩阵上用 `U.norm(dim=0, keepdim=True)`，广播除回各行 | 该优化器函数里没有跨卡求和。单设备持有整表时，直接算就是全列长度；拿普通的本地分片直接调用就只算出本地长度。[个人实现第 91–95 行](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L91) |
| NVIDIA NeMo Emerging-Optimizers | `sinkhorn_balance` 在传入的二维张量上用 `vector_norm(dim=0)` | 该参考函数本身没有跨行分片的集合通信，适合在完整张量上核对归一化结果。[第三方实现第 74–91 行](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/0e4fbc3bef78ac8845e792561ca377df79be77d2/emerging_optimizers/orthogonalized_optimizers/sinkhorn_utils.py#L74) |
| 同事版 FSDPTurbo | 通用入口根据全表掩码累加本卡各块的列平方和。FP8 全 DDR 工作区提前计算首轮统计，本卡有屏蔽行时按掩码重算该轮局部和；后续轮次按块累计。 | **有**。两条路径均在行分片组归约 FP32 列平方和，再开根号、加 ε、取倒数。未传 `shard_group` 时只做本地统计。[通用入口](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/step.py#L160) · [FP8 工作区](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/ddr.py#L236) |
| 带教版 ActiveRowAdam | 按 Adam 公式更新 Engram 表 | 这条优化器路径没有 Sinkhorn 列平衡步骤。[带教分支实现](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/engram_optimizer.py) |

对表宽 $n=256$ 的例子，每轮每张卡参与归约的是 **256 个 FP32 数**，即 1 KiB 的统计向量；实际链路流量随分片组和通信算法而变。论文 $K=11$ 有 5 次列归约，同事默认 $K=5$ 有 2 次。每次都要用本轮新统计；最开始求掩码所需的有效行数和行长度总和另计。每张真实表行在组内应只计一次，填充行和重复副本都应排除；即使某卡没有有效行，也应以全零统计参加同一轮通信。同事的分布式小表用例逐分片核对整表参考结果，FP8 全 DDR 验收还将大表写回与同配方稠密 HBM 路径对照。本文核查源码和既有报告，没有重新启动 NPU 测试。[分片测试源码](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/tests/system_tests/ops/check_engram_sinkhorn_distributed.py) · [对应提交的验证报告](https://gitcode.com/sparse/FSDPTurbo/blob/bdf1ab024d877742c060c05b0b234e38bb73c644/reports/sinkhorn-fp8.md)
