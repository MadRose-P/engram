# 双融合·卸载：先搬旧状态，等梯度齐了再更新

[三种方案](README.md#三种方案)中，C 固定使用**跨步流水**。B 和 C 的设备核、梯度输入格式、权重写回规则相同。C 用主机内存保存两张表的权重 W 和动量 M，显存只留一张表大小的暂存槽。H2D 指主机到卡，D2H 指卡到主机。下面 T1、T4 分别是第 1、4 层（从 0 编号）的两张表。

**当前怎样 load？** T1、T4 各有一份锁页的主机 W/M；G 在 HBM。首表预取和两表交接都用 PyTorch `copy_(non_blocking=True)`，上传流把旧 W/M 搬到一个可复用的 HBM 槽，计算流等该槽就绪。然后 Ascend C 的 `loadGM` 才把 HBM 中的数搬入 UB。准备时每块读 16 行旧 M 和 G；写回时每块读 16 行新 M、G、W 和 r，每核还读一次 c。核里没有把主机裸指针当作显存指针使用。[暂存槽与事件](validation/benchmark_sinkhorn_overlap.py#L36) · [Ascend C 搬入](validation/sinkhorn_ascendc.asc#L171)

| 时机 | B 双融合·不卸载 | C 双融合·卸载 |
|---|---|---|
| 本步前向 | NPU 取 FP8 行转 BF16 | CPU 取 BF16 查表副本 |
| 前向结束到反向期间 | W/M 已在卡上 | H2D 预取 T1 旧 W/M，同时做反向 |
| 持有者合并梯度 | NPU 按行累加 FP32 | CPU 按行累加 FP32 |
| 准备好 G | NPU 上的 BF16 稠密分片 | NPU 上的 BF16 稠密分片 |
| 允许开始写表 | 全部梯度就绪后 | 全部梯度就绪后 |
| 更新 T1 | 融合准备、重建方向、融合写回 | 融合准备、重建方向、融合写回 |
| 两表交接 | W/M 已在卡上 | T1 新 W/M 分块 D2H，T4 旧 W/M 分块 H2D |
| 更新 T4 | 融合准备、重建方向、融合写回 | 融合准备、重建方向、融合写回 |
| 主干更新前 | 无主机查表副本 | 启动 T4 回传；等完 T1 回传，按掩码刷新 T1 |
| 下一步前向 | NPU 取 FP8 行转 BF16 | T1 已刷新；取 T4 前等完 T4 回传和刷新 |

**为什么一个槽能同时搬入和搬出？** 每块最多 131,072 行。先回传 T1 的第 1 块；完成事件到达后，上传流才可以用相同地址接收 T4 第 1 块。此时另一条流可以回传 T1 第 2 块。相同地址按先后顺序使用，不同地址可以并行。T4 等全部块到齐才更新。只切搬运，不拆分全表阈值和列统计。[预取与交接](validation/benchmark_sinkhorn_overlap.py#L80)

**为什么能跨步？** 下一步先经过 T1，较晚才查 T4。T4 回传时主干可以做 AdamW 和下一步前几层计算。进入 T4 前，前置钩子要确认该表已回传并完成刷新。计时窗口结尾没有下一步来等，也要主动排空。[等待与排空](validation/benchmark_sinkhorn_overlap.py#L56)

**为什么不在 T4 梯度刚到时直接更新？** 训练器可能要用主干和两张表的全部梯度算一个统一裁剪系数，或者因溢出跳过整步。提前搬入旧值不会改参数；提前写入新 M、W 则很难撤销。三方案主表使用相同的等待时机，没有执行全局裁剪。下方的 DDR 独立实验另测了两微批累积和主仓全局裁剪。查表副本只是新 W 的 BF16 展开，不是另一套独立训练的参数。

**容量和代价。** 每卡每表 W/M 约 3.84 GB，两表跨步移走约 7.68 GB，但更新时要搬回一张。两张 G 一直在卡上。主机还需 BF16 查表副本，W/M 与副本合计约 10.75 GB/卡。W/M 双向每步约 15.36 GB/卡。暂存槽与前向激活共存，深层模型要重新测峰。四卡 TileLang 从 B 的 735.25 ms、11.27 GB 到 C 的 932.15 ms、7.43 GB。差额还包括查表、归并、刷新和资源争用。[完整同场数据](SINKHORN_RFC_HANDOFF.md#双表整步)


## 映射 DDR：把 T4 的搬入交给向量核

这是 C 双融合·卸载内部的**搬运实验**。前面的三方案主表仍用原来的跨步流水。首表预取已与反向传播重叠：在[四卡 Ascend C 主对照](validation/review-20261225-ends/ptb4.json)中，预取本身约 77 ms，计算流实际等它约 0.02 ms；两表交接约 138 ms。因此训练实验只替换交接时 T4 的搬入。T1 的预取、两张表的回传、更新核、查表和刷新时机保持一致。

[MemFabric 的本地 DRAM 映射](https://gitcode.com/Ascend/memfabric_hybrid/blob/207e07494fe56e4f14f14d0da431177d4f608d11/src/acc_offload/csrc/aicore/acc_offload_local_dram_mte_entry.cpp#L18)先建池，再取设备可访问的地址。[搬运核](https://gitcode.com/Ascend/memfabric_hybrid/blob/207e07494fe56e4f14f14d0da431177d4f608d11/src/hybm/csrc/copy_extend/hybm_copy_kernel.cpp#L43)把读 UB、等读完、从 UB 写出分成独立操作。我们已有本机锁页 W/M，用 CANN 9.2.1 的 `aclrtHostRegisterV2` 和 `aclrtHostGetDevicePointer` 实现同类本机直访。**测的是这条访问路径，未调用 MemFabric 的建池或拷贝接口。** 映射只让 NPU 能寻址，数据仍要跨主机和卡之间的链路。

| 读法 | T4 的 W | T4 的 M | 在 UB 做什么 |
|---|---|---|---|
| 原异步拷贝 | 主机 → HBM | 旧 M 从主机 → HBM | 原准备核读旧 M 和 G，算新 M 和行长度 |
| 映射搬运 | 主机 → UB → HBM | 旧 M 从主机 → UB → HBM | 搬运核只转存，原准备核读旧 M 和 G，算新 M 和行长度 |
| 映射读 M 并准备 | 主机 → HBM | 旧 M 从主机 → UB | 直接与 HBM 读来的 G 计算，只把新 M 和行长度写入 HBM |

第三行确实在两次搬运之间做了计算。每个向量核拿到 16 行旧 M，等 MTE2 读完，调用与当前准备核相同的 `prepareVF`，等计算完再让 MTE3 写出。后面五轮和最后写回都需要新 M，所以让新 M 留在 HBM；没有每轮回主机读 M。T4 全片就绪后才能开始筛行。第三行只在独立核实验中验证。[两个实验核](validation/sinkhorn_mapped.asc)

### 单独读取与双向交接

每卡 3,000,320 × 256，稠密 G，M 为 3.072 GB，W 为 0.768 GB。单位 ms；为排除分配差异，独立搬运实验的三列共用同一批已注册的主机张量；后面的训练对照只有映射版注册。每档预热 3 次，轮换顺序测 18 次，每次先取最慢卡，再取中位数。两表交接包含 T1 的 W/M 和掩码回传、T4 的 W/M 搬入、T4 的准备核，不包括后续归一化。原版和映射版都等 T1 对应块回传完成才覆盖，分块均为 131,072 行。裸搬运核内部用两块 64 KiB UB 缓冲。表中不含一次性注册；同组四卡每进程注册 W/M 耗时 235～281 ms，按常驻主机存储复用。

| 计时范围 | 原异步拷贝 | 映射搬运 | 映射读 M 并准备 |
|---|---:|---:|---:|
| [单卡，只读 M](validation/review-20261225-ddr/load1.json) | 61.02 | 64.45 | — |
| 单卡，读 M 并准备 | 63.88 | 67.27 | 64.46 |
| [四卡，只读 M](validation/review-20261225-ddr/load4.json) | 64.96 | 64.50 | — |
| 四卡，读 M 并准备 | 68.23 | 67.32 | 64.48 |
| 单卡，交接并准备 | 87.38 | 85.41 | 83.79 |
| [双卡，交接并准备](validation/review-20261225-ddr/load2.json) | 99.09 | 85.59 | 86.66 |
| 四卡，交接并准备，0/1/2/3 | 140.36 | 130.45 | 130.27 |
| [四卡，交接并准备，3/5/6/7](validation/review-20261225-ddr/load4_split.json) | 104.22 | 92.67 | 94.61 |

单向读不稳定提速。交接时有两路同时搬，映射读改用向量核的搬运单元，回传仍走原来的下载流。**同组四卡只改搬运就少 9.91 ms，两种映射路径只相差 0.19 ms**，另一组四卡反而慢。第三行还改变了 W 的搬入方式，不能把两者的全部差额单独归因于融合。两组四卡的主机内存亲和性不同，只在每行内比较。

### 六层双表：只替换 T4 的搬入

四卡 0～3，Ascend C，两张表每卡各 3,000,320 行。这里每步的 4 条序列拆成两个微批，每个微批 2 条、各 128 个预测目标；两次反向后才允许一次优化器更新。**每步的前向、反向调用次数和裁剪路径都与主表不同，不能拿本表与前面的 936.37 ms 直接相减。** 两轮各自重新构建相同初态，预热 6 步，连续计时 30 步，末步排空。下面的交接仅计 T1 回传至 T4 到齐，不含 T4 的准备核。末表等待指下一次前向读 T4 前，等上一步回传完成的时间；它与交接发生在不同位置。

| 训练窗口 | T4 搬入 | 交接 P50 ms | 末表等待 P50 ms | 整步均值 ms | 单卡张量峰值 GB |
|---|---|---:|---:|---:|---:|
| [先测原异步拷贝](validation/review-20261225-ddr/paired4.json) | 原异步拷贝 | 137.64 | 26.07 | 1624.08 | 7.323 |
| 同一轮 | 映射搬运 | 129.23 | 36.73 | 1607.80 | 7.323 |
| [先测映射搬运](validation/review-20261225-ddr/reverse4.json) | 原异步拷贝 | 137.71 | 28.82 | 1617.37 | 7.323 |
| 同一轮 | 映射搬运 | 129.14 | 35.23 | 1615.60 | 7.323 |

**结论：保留映射搬运实验，默认仍用原异步拷贝。** 交接 P50 两轮分别少 8.41 和 8.56 ms，但末表等待变长。整步均值分别少 16.27 ms（1.00%）和 1.77 ms（0.11%），不能承诺稳定的整步加速。各段取最慢卡再取中位数，整步取最慢卡的窗口总时间除以 30，不能把各段差值直接相加。以上差值均按未舍入样本计算。首轮未观察到同卡其他进程，第二轮测试原异步拷贝时观察到同卡进程，两轮不合并。映射没有取消 HBM 中的一张表暂存槽，也没有减少跨主机链路的字节数。

### 框架边界

1. [主仓训练器](https://gitcode.com/Ascend/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/training/trainer.py#L275)在微批累积边界执行优化器步骤。允许先搬**只读旧值**，但预取本身不能写入新 W/M、改变步数或清空梯度。原型在前向之后只预取 T1；映射搬运只在已进入优化器、T1 已经更新之后读取 T4。
2. [独立训练驱动](validation/benchmark_sinkhorn_mapped_ptb.py#L46)把主干的复制梯度和路由到表持有者的梯度各平均一次，调用主仓 `clip_grad_norm`。实际走 [HostOffloadEngram 的全局裁剪](https://gitcode.com/Ascend/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/models/deepseek/deepseek_v41/engram/host_offload_engram.py#L496)，用同一个系数缩放主干与两张表，再把表梯度填到 G。30 个计时步有 13 步实际触发，36 步最大裁剪前范数为 1.4623。两组都先更新主干，再按 T1、T4 顺序更新两张表；每表仍做 1 次筛行和 5 次列统计的跨卡求和。
3. 沿用相同的分片、上传和下载流、槽位释放事件、T4 查表前等待以及排空规则。两轮四个窗口的逐步全局平均 loss、记录的裁剪前范数、末步主干参数和分片 W/M/掩码摘要、排空后的 BF16 查表副本摘要一致。每个窗口另逐元素校验副本等于 FP8 W 的解码值。计时外模拟预取后取消，W/M 和副本摘要不变；再用合成梯度强制两表连续更新两次，确认同一映射重复使用也能看到新值。
4. **这里验证的是两种搬入路径的等价性。** 主仓仍用自己的 [EngramOptimizer](https://gitcode.com/Ascend/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/models/deepseek/deepseek_v41/engram/engram_optimizer.py#L560)。没有替换它的参数组、学习率调度、状态或保存格式。主仓接入还须覆盖多副本及不等长分片、真正的溢出跳步、训练器保存和恢复、异常中断、主机存储重分配后重新映射。预取后取消不等于通过框架的全部跳步和恢复测试。

### 复现实验

沿用[隔离环境和设备规则](SINKHORN_RFC_HANDOFF.md#复现环境与命令)，CANN 9.2.1，950DT。另编实验库，不替换默认库。注册一次，使用结束后等设备读完再解除注册；映射或对齐失败时报错，不静默切换路径。`load_m` 只读 M，`load_prepare` 再含准备，`exchange_prepare` 包含双向交接及准备；`dma/copy/fused` 对应上表三列。

```bash
export ENGRAM_ASCENDC_LIB="$OUT/mapped.so"
bisheng -O2 -fPIC -std=c++20 -mllvm -cce-aicore-dcpreload-args=false --npu-arch=dav-3510 \
  -shared validation/sinkhorn_mapped.asc -o "$ENGRAM_ASCENDC_LIB" -lascendcl
# 在获准使用的 1、2 或 4 张设备上，将 P 设为对应卡数
P=4
torchrun --standalone --nproc-per-node="$P" validation/benchmark_sinkhorn_mapped.py \
  --output "$OUT/load$P.json"
# 两轮四卡训练，第二轮仅交换两种搬运的运行先后
torchrun --standalone --nproc-per-node=4 validation/benchmark_sinkhorn_mapped_ptb.py \
  --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --output "$OUT/paired4.json"
torchrun --standalone --nproc-per-node=4 validation/benchmark_sinkhorn_mapped_ptb.py \
  --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --reverse --output "$OUT/reverse4.json"
```

[独立搬运驱动](validation/benchmark_sinkhorn_mapped.py) · [六层双表驱动](validation/benchmark_sinkhorn_mapped_ptb.py) · [原始样本](validation/review-20261225-ddr) · [离线校验](validation/verify_sinkhorn_review.py)
