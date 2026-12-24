# FSDPTurbo 的 Engram 训练卸载实现

本页记录早期 ActiveRowAdam 分支，适合查哈希、门控和分片入口。当前六层实验中，主干用 AdamW，两张表用 SinkhornMomentum。两者的状态大小、哪些行需要更新、要不要做跨卡列统计都不同。[先看训练过程](SINKHORN_WALKTHROUGH.md) · [当前实验的对照条件](SINKHORN_RFC_HANDOFF.md)

**带教分支优化的是训练步末尾的表更新。** 原有实现已经能把 Engram 权重按行分片，保存在 CPU 内存中，前向时按需取行，反向时汇总梯度。分支要解决的问题是：当一次训练命中本地分片的大半行时，在 CPU 上逐行收集、计算、写回，可能比分块送到 NPU 连续计算更慢。

## 本地代码版本

| 用途 | 相对本目录的位置 | 分支与提交 |
| --- | --- | --- |
| Ascend 上游，对照框架和后续主线变化 | [ref/FSDPTurbo-upstream](https://gitcode.com/Ascend/FSDPTurbo/tree/118e5829d07e2c8ca0af39d6bcf09b162b67d66c) | `main` · `118e5829d07e2c8ca0af39d6bcf09b162b67d66c` |
| 带教分支，后续测试对象 | [ref/FSDPTurbo-optimizer](https://gitcode.com/wangqin01/FSDPTurbo/tree/082a22177e04d77dec789e2552137585151e2da0) | `opt/engram-optimizer` · `082a22177e04d77dec789e2552137585151e2da0` |
| 论文作者的参考实现，适合跟读哈希和门控 | [engram_demo_v1.py](https://github.com/deepseek-ai/Engram/blob/main/engram_demo_v1.py) | [DeepSeek Engram](https://github.com/deepseek-ai/Engram) |

两份 FSDPTurbo 代码的最近共同祖先是 `db33a84024bc263bb95f06e1353caf992060d4fe`。从这个版本到带教分支有 8 个提交，净改动涉及 25 个文件。直接对比今天的两个分支顶端还会看到上游独立开发的内容。下文只把共同祖先之后、带教分支一侧的变化归入本次优化。[Ascend 上游](https://gitcode.com/Ascend/FSDPTurbo) · [带教分支](https://gitcode.com/wangqin01/FSDPTurbo/tree/opt/engram-optimizer)

## 沿着一步训练读代码

| 环节 | 数据在哪里，谁负责 | 入口 |
| --- | --- | --- |
| 装配 | 训练示例按模型配置创建 Engram，设置并行分片，给主干参数和 Host 表分别选优化器，再把两者接入同一个训练步 | [train.py](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/examples/deepseek_v41/train.py)，见 `build_model`、`build_optimizer` |
| 算行号与门控 | `NgramHashState` 从 token 序列生成行号。`Engram.forward` 读取向量，计算投影与门控，将结果融合进主干 | [engram.py](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/engram.py) |
| 分片与前向 | 每个训练进程（rank）持有自己负责的一段 BF16 表行。四卡配置选 PyTorch 的 `host_offload` 后端；它把重复行号去重，按所属进程交换请求，持有者从 CPU 取行，再把向量送回请求方 | [host_offload_engram.py](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/host_offload_engram.py)，见 `shard_`、`_TorchHostFetch.forward` |
| 反向与裁剪 | 重复引用同一行的梯度相加，并沿通信路径送回持有者。表保存待处理的行号与梯度，供裁剪或优化器使用时在 CPU 上归并为按行稀疏的 FP32 梯度 | 同文件的 `_TorchHostFetch.backward`、`_materialize_pending_sparse_grad` |
| 更新与写回 | `ActiveRowAdam` 的一阶、二阶矩均为 FP32，与本地表分片等形。权重及两份状态在步间都保存在 CPU。每个参数元素的常驻成本为 2 + 4 + 4 = 10 字节，另外还要容纳梯度及临时缓冲 | [engram_optimizer.py](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/engram_optimizer.py)，见 `initialize_state`、`step` |

论文中的 V4.1-Flash 采用 FP8 表和带 Sinkhorn 平衡的动量更新。此分支的四卡示例采用 BF16 表，Engram 使用只更新命中行的 Adam，主干配置为 AdamW。因而此次对比回答的是同一套 ActiveRowAdam 更新如何在昇腾上做得更快。[V4.1-Flash 报告，第 2.5 节](https://arxiv.org/html/2609.19969v1#S2.SS5) · [四卡示例](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/examples/deepseek_v41/config_4p_A5.yaml)

这里的“只更新命中行”是 ActiveRowAdam 的规则。[三种 SinkhornMomentum 方案](README.md#三种方案)都按含历史动量的方向在全表筛行，所以[本步未命中也可能过筛](SINKHORN_RFC_HANDOFF.md#命中行非零梯度行和过筛行)。

## 带教分支改了什么

- **按活跃比例切换更新路径**（`1f2d2e0`）。活跃比例等于本步去重后的命中行数除以本地分片行数。低于阈值就由 CPU 取出这些行更新。达到阈值则以分片内的连续块为单位，把权重及两个矩送入加速器，在行掩码下计算并写回 CPU。掩码确保未命中行的权重和动量都保留原值。阈值默认 0.5，`null` 强制稀疏，`0.0` 强制稠密。[ActiveRowAdam](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/engram_optimizer.py)
- **构造高命中率的工作负载**（`2a04dd3`）。`engram_slots_per_hash` 默认 1。四卡示例设为 52741，每次哈希命中后在持有者本地扩展到多个槽位，前向取均值，反向均摊梯度。跨进程仍只传每次请求的向量，本地被读写的表行大幅增加。这是分支为测试优化器构造的压力条件，也改变了参与一次查表的行数。[四卡模型结构](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/examples/deepseek_v41/model_config/config_4p_A5.json)
- **把上传提前到梯度裁剪阶段**（`f830a04`）。若某张表上一步走稠密路径，训练器在本步裁剪前调用 `pre_clip_stage`，先异步上传权重和两个矩，裁剪后再传梯度并更新。代码会保存已上传的各块，直到更新时逐块消费。因此评估显存时，应把预搬的整份本地分片状态也算进去。[训练器](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/training/trainer.py) · [预搬与分块更新](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/fsdp_turbo/models/deepseek/deepseek_v41/engram/engram_optimizer.py)

## 后续测试从哪里接上

带教分支带有两份四卡对照 YAML，它们仅在更新阈值上不同，都启用 Host 卸载。模型结构是 4 层，只有编号 1 的层启用 Engram，表有 16,003,270 个逻辑行，每行 256 个元素。四个进程合计约需 41 GB 十进制主机内存，仅计表和两份矩。分词器、模拟图文 JSONL 和 JPEG 已随分支拉取。示例默认随机初始化，可用来比较更新路径，无需下载完整发布模型权重。[稀疏配置](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/examples/deepseek_v41/config_4p_A5_sparse.yaml) · [稠密配置](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/examples/deepseek_v41/config_4p_A5_dense.yaml)

分支 README 记录，四进程、每进程约 82% 行活跃时，优化器更新环节的历史耗时为稀疏路径 4102–4518 ms、稠密路径 656–680 ms、提前上传后的稠密路径 428–445 ms。最后一项已将部分上传移到裁剪阶段。后续若要判断训练实际收益，应同时看完整训练步耗时、峰值显存和主机内存，并在相同输入下比较 loss、梯度范数及更新后的表行。这些数字均来自带教分支的记录，本机尚无测量结果。[示例 README 的对照表](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/examples/deepseek_v41/README.md#dense与sparse更新路径对比)

与本机衔接时有两个已知的路径和配置问题。模拟样本的图片字段写的是原机器的绝对路径，对应 JPEG 已在本地同一数据目录。`run_4p.sh` 默认选择设备 4–7，并写死 CPU 绑核范围。两者都需要和实际测试机器对照。[数据目录](https://gitcode.com/wangqin01/FSDPTurbo/tree/082a22177e04d77dec789e2552137585151e2da0/examples/deepseek_v41/DSV41/datasets/mock) · [四卡入口](https://gitcode.com/wangqin01/FSDPTurbo/blob/082a22177e04d77dec789e2552137585151e2da0/examples/deepseek_v41/run_4p.sh)

126 机器的训练流程按任务说明应从第 3 节衔接。当前环境无法解析该华为云文档域名，第 3 节的环境约定、路径和步骤仍待原文核对。本次只下载、阅读和比对文件，未执行项目脚本、训练、测试或性能采集。
