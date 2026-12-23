# 测困惑度是为了验收融合，还是选择权重写回方案？

**验收双融合时，先判断同一输入下的更新是否一致，再比较相同工作量的显存和耗时。** 本轮在四张 Ascend 950DT 上复跑，官方核·卸载和双融合·卸载在 256 步里都只改变了一行的数值。冻结两张表后，逐步训练损失和测试困惑度也能完全复现。因此，这组 PTB 分数对漏更新不够敏感。建议把直接写回的舍入问题列入精度配方讨论，不作为本次融合实现独有的缺陷。

### 如何向专家确认验收范围

**可以先把它作为两套实现共有的精度现象，不判为双融合缺陷。** 算出非零更新量后，先在 FP32 中做减法，再把**新权重**舍入到单位尺度 FP8。比如 −0.234375 减去 0.000877149 约为 −0.23525216，还没越过与相邻 FP8 值的中点 −0.2421875，所以存回的仍是 −0.234375。动量另存为 FP32，仍在更新。[实际坐标和舍入边界](SINKHORN_ACTIVITY.md#一次被舍入的更新和一次保留下来的更新)

- **替换算子是否等价？** 默认系数 0.00018 下，下面两套卸载方案都只改变同一行。另用 0.00045 做[写回诊断](SINKHORN_LIVE_UPDATES.md)，产生了 970,515 次 FP8 元素数值变化，64 次表更新逐次全量比较均无差异。这给出了权重确实改变时的证据，不能把诊断系数当作训练建议。
- **产品训练是否会丢掉同样的小更新？** [公开的最终归一化核](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L141)只输出 FP32 方向。[减法、限幅、转 FP8](validation/benchmark_sinkhorn_tilelang.py#L65)由项目调用端实现。检查点有块尺度，本实验却用单位尺度直接写回。两组结果一致不能证明 DeepSeek 训练也只改一行，或这种写回就能满足收敛要求。

**建议请专家确认：** 目标训练用什么 FP8 分块尺度和舍入方式，是否有高精度主权重或舍入残差？本次交付是否以相同配方下权重、动量、掩码等价为准？若还需证明训练有效性，应采用哪组训练配置、对照指标和容差？

## 一、主对照只替换算子

六层主干、词级 PTB、种子 1541，每步 2,048 个预测目标，256 步共 524,288 个目标。各组主干与初始查表值相同。[四种方案](README.md#四种方案)中，官方核·卸载用 DeepSeek 的动量、行归一化与列统计、卡内归约和最终方向四个核。调用侧补全全局阈值、跨卡归约、学习率和 FP8 写回。双融合·卸载把准备和写回放进核内，使用相同的数学配方与量化规则。[模型和逐步训练方式](SINKHORN_PTB_VALIDATION.md)

| 对比 | 结果 | 能支持的结论 |
|---|---|---|
| 官方核·卸载与双融合·卸载，都直接写回单位尺度 FP8 | 两组都只在第 227–230 步由 rank 1 的层 1 每步改变 1 行。两组的 2,048 条逐层逐卡计数、256 个训练 loss、验证和测试指标、末步主干、权重、动量与查表副本摘要均相同 | 该现象可由两条路径共同复现。逐卡计数不等于每步做了整表逐元素比对 |
| 官方核·不卸载 → 双融合·不卸载，独立更新，300 万行 × 256，四卡 | 之前逐元素核对共 30.72 亿个权重，FP8 字节差、动量最大误差和掩码差均为 0。张量峰值 14.650 → 5.420 GB，P50 52.74 → 39.79 ms | 在这些输入上实现数值对齐，降低峰值与设备耗时 |
| 官方核·卸载 → 双融合·卸载，关闭诊断的四卡双表 PTB | 整步张量峰值 16.38 → 7.16 GB，整步 P50 1,459.89 → 1,404.23 ms，吞吐提升 3.72% | 缩比配置下的一次配对测量，不代表 10T 训练收益 |

[官方核·卸载逐行计数](validation/ptb_official1541.json) · [双融合·卸载逐行计数](validation/sinkhorn_ptb_rounding.json) · [稠密单表对照](validation/sinkhorn_dense_writeback_results.json) · [原始无诊断训练](validation/sinkhorn_ptb_results.json)

## 二、为什么加冻结表和 FP32 主权重

冻结表是对测试本身的检查。它保留查表、门控、反向和梯度收集，只跳过两张表的权重与动量更新，主干继续训练。直接写回组则正常执行全部更新。若两条曲线相同，仅凭曲线相同就无法排除表更新失效。冻结表不等于移除 Engram，固定记忆向量和可训练的门控仍可能起作用。

FP32 主权重组是独立的实验选项。将同一份初始 FP8 值精确展开成主权重，每步从上一步 FP32 主权重继续减去更新，限幅至 ±448，再产生本步 FP8 查表值。每轮舍入掉的尾数留在主权重中。没有改学习率，也没有把全模型或前向查表都改成 FP32。

| 256 步后 | 冻结表 | 双融合·卸载（直接 FP8） | 实验变体：双融合·卸载加 FP32 主权重 |
|---|---:|---:|---:|
| 层 1 末步相对初始值变动的 FP8 行 | 0 | 1 | 1,033,500 |
| 层 4 末步相对初始值变动的 FP8 行 | 0 | 0 | 1,033,549 |
| 固定验证集困惑度 | 338.79 | 338.79 | 334.26 |
| 整个测试集困惑度 | 277.97 | 277.97 | 273.60 |
| 整个测试集 Top-1 | 17.00% | 17.00% | 17.32% |
| 固定末步主干，换回初始表后的验证困惑度 | 338.79 | 338.79 | 337.98 |

冻结和直接写回的 256 个训练 loss、验证与测试结果及末步主干摘要完全相同。主权重组从第 3 步开始出现 loss 差异。固定主权重组训练完成的主干，仅将两张查表副本替换为初始化时的值，再跑相同的 16,384 个验证目标，困惑度由 334.26 升到 337.98。这说明该次训练末步的模型确实利用了更新后的表。结论限于这次配对运行，尚无跨种子和生产规模证据。[冻结组](validation/ptb_frozen1541.json) · [主权重与直接写回的配对运行](validation/ptb_master1541.json)

困惑度 PPL 来自模型给真实下一个词分配的概率。对逐词负对数概率求平均，再取指数，等价于把这些概率的几何平均取倒数。两个正确词分别有 50% 和 12.5% 的概率时，几何平均是 25%，PPL 为 4。测试集统计 82,429 个预测目标，排除尾部填充。相同数据、分词和上下文下，PPL 越低，模型给真实词的几何平均概率越高。它衡量整个模型的预测，无法单独证明优化器等价、吞吐提升或 10T 收敛。[实际评分代码](validation/validate_sinkhorn_ptb.py#L256)

## 三、精度依据和实验成本

| 张量 | 公开证据 | 本项目四卡 PTB |
|---|---|---|
| Engram 查表权重 | [DeepSeek 报告 §3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3) 说明 FP8 存取，取值与尺度一同给后续 GEMM。服务器检查点两表为 F8_E4M3，每行 256 个值另配 8 个 F8_E8M0 尺度 | 解码检查点后重新量化到单位尺度 FP8，再展开到 BF16 主机查表副本。原尺度未延续到训练 |
| 梯度 G | [公开动量核](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L13) 接受 BF16 或 FP32 | 主机 FP32 归并，平均后转 BF16 散写到 NPU |
| 动量 M | 同一接口可原地更新 BF16 或 FP32 动量 | FP32 跨步保存，以减少反复衰减和累加的舍入 |
| 候选方向、行列统计 | [公开参考实现](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/torch/engram.py) 使用 FP32 | FP32，在核内按需重建方向 |
| 训练主权重 | 上述材料未说明是否另存高精度主权重。发布检查点未包含可据此判断的优化器状态 | 默认直接写回 FP8。仅实验组增设 FP32 主权重 |

FP32 同时有更大的数值范围和更细的局部间距。上轮选择 FP8 W、BF16 G、FP32 M 是为了让 300 万行 × 256 的三份张量共占 5.376 GB，给 6 GB 单表预算留下工作空间，同时保留跨步动量的精度。仅把 G 改为 FP32 就要再加 1.536 GB。早期另一个 DDR 试验用过单位尺度 FP8 梯度，[小模型 32 步中仅保留 0.355% 的非零梯度元素](SINKHORN_LOCAL_VALIDATION.md)，因此本次未采用该输入格式。

主权重原型在主机额外保存每卡每表 3.072 GB，设备上以 131,072 行为一块复用 128 MiB 暂存。新路径上行传 FP32 主权重和动量，下行传这两者及 FP8 投影，每卡每表每步合计 13.057 GB，直接写回为 7.681 GB。仅计上述张量的逻辑载荷。末步保存初始对照和计算摘要的开销在计时窗口外。

同一次配对运行，直接写回与主权重的主干、数据顺序、精度和权重步长相同。二者整步 P50 分别为 1,422.42 与 1,591.72 ms，单卡整步张量峰值 7.156 与 7.273 GB，吞吐 1,454.74 与 1,276.52 词/s。主权重增加约 11.9% 整步时间。该成本与困惑度差异属于写回方案，不能计为双融合·卸载相对官方核·卸载的收益。[分块更新](validation/sinkhorn_tilelang_update.py#L120) · [写回核](validation/sinkhorn_tilelang_recompute.py#L139)

## 四、缩比和量化尺度分别影响什么

四组首步都取同一训练文本的开头。保留宽 256 的缩比主干、PTB 词表、两张各约 1,200 万行的表、更新系数 0.00018。分别放大输入批量、恢复 40 层深度、恢复原模型的两处 Engram 位置。每组只跑一步，统计两张表的行数之和。改变层数也会影响随机初始化序列。这里的 40 层主干仍远小于发布模型。

| 主干层数 | Engram 索引 | 每步预测词数 | 过筛行 | 单位尺度实际变动行 | 固定检查点块尺度回放变动行 |
|---:|---|---:|---:|---:|---:|
| 6 | 1、4 | 2,048 | 14,319 | 0 | 7,856 |
| 6 | 1、4 | 8,192 | 53,271 | 0 | 29,155 |
| 40 | 1、4 | 2,048 | 14,319 | 0 | 7,762 |
| 40 | 1、14 | 2,048 | 14,319 | 0 | 7,798 |

首步扩大批量或改变层数和位置，都没有消除单位尺度的舍入现象。表长、宽度、语料、学习率、梯度分布和跨步命中仍可能改变结果。仅靠这四组不能判断完整模型会怎样。

最后一列在相同更新方向下单独回放。设原始 FP8 编码解码后为 $q$，每 32 个值共享尺度 $s$，权重为 $sq$。保持该尺度不变，回放 $Q(q-\Delta/s)$ 并与 $q$ 比较。单位尺度路径则从 $Q(sq)$ 出发。两者以同一检查点为来源，各自的可表示初值不同。四组的单位尺度回放和实际写回均无元素差异。第一组块尺度回放中有 3,628 个坐标的舍入前值超出 ±448，需要限幅。该回放没有重新计算前向和梯度，也没有模拟训练中更新尺度的规则。变动行数不能换算成训练收益。[首步脚本](validation/probe_sinkhorn_scale.py) · [分卡记录与尺度分布](validation/ptb_scale_check.json)

## 五、正确性和复现

新增的主权重原型单独对照官方 PyTorch 参考函数组合。四个不等长分片有 259、515、773、256 行，暂存块大小为 256 行，覆盖尾块、零行、零列、限幅和仅靠历史动量更新。连续 16 步中，FP32 主权重最大绝对差为 $6.71\times10^{-8}$，动量、掩码、FP8 投影与参考结果均无差异。第 1 步没有 FP8 行变化，第 16 步相对初始值有 1,545 行变化。[对照脚本](validation/check_sinkhorn_master.py) · [逐步对照结果](validation/sinkhorn_master_check.json)

沿用[四卡实验环境](SINKHORN_ACTIVITY.md#复现)。设置 `TILEKERNELS_ROOT` 为固定版本 TileKernels 的根目录，并将其与 FSDPTurbo 放入 `PYTHONPATH`。以下任务各自通过卡池运行，按服务器当前租约上限提交。诊断运行只用于数值比较。

```bash
mkdir -p "$OUT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
npu-run submit 4 --minutes 19 -- torchrun --standalone --nproc-per-node=4 \
  validation/validate_sinkhorn_ptb.py --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" \
  --modes baseline --row-counts --compare-initial --output "$OUT/ptb_official1541.json"
npu-run submit 4 --minutes 12 -- torchrun --standalone --nproc-per-node=4 \
  validation/validate_sinkhorn_ptb.py --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" \
  --modes frozen --compare-initial --output "$OUT/ptb_frozen1541.json"
npu-run submit 4 --minutes 28 -- torchrun --standalone --nproc-per-node=4 \
  validation/validate_sinkhorn_ptb.py --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" \
  --modes fp32_master fused_prepare_writeback --compare-initial --output "$OUT/ptb_master1541.json"
npu-run submit 4 --minutes 5 -- torchrun --standalone --nproc-per-node=4 \
  validation/check_sinkhorn_master.py --output "$OUT/sinkhorn_master_check.json"
npu-run submit 4 --minutes 10 -- torchrun --standalone --nproc-per-node=4 \
  validation/probe_sinkhorn_scale.py --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" \
  --output "$OUT/ptb_scale_check.json"
```

初次顺序运行冻结和直接写回时，第二组在 TileLang 编译阶段中断。冻结组已完成并单独保存。随后在固定源码下完整重跑主权重和直接写回两组，性能对比只用这次配对数据。所有组的主干、权重与查表副本初态摘要相同。初表替换只在测试和最终状态采样后执行，不会改变已记录的训练轨迹。
