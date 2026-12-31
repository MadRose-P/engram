# Engram · SinkhornMomentum

**2026-12-31 · [八卡十层：夜间实测与未完成项](SINKHORN_RFC_HANDOFF.md#八卡十层夜间实测与未完成项)**：九组中完成两组，DeepSeek 和双融合 Triton 各训练 90 步。完整均步 918.22 / 904.88 ms。逐卡完成时刻已记录，六次求和只有一个预热样本。[八卡数据和逐卡表格](validation/review-20261231-vp8/)

**2026-12-30 晚 · [四卡训练内的算子时间和卸载分段](SINKHORN_RFC_HANDOFF.md#四卡训练内的算子时间和卸载分段)**：每卡每表约 7.13 万行，轻量计时的两表设备调用合计中位数为 DeepSeek 19.27 ms、双融合 Triton 14.39 ms、双融合 Ascend C 11.53 ms。含六次求和及等待（每张表），不能直接当作本地核加速比。[指标边界图](SINKHORN_FUSED_IMPLEMENTATION.md#框架侧改了哪些地方) · [逐卡记录](validation/review-20261230-timing/)

**2026-12-30 下午 · [四卡单表更新与训练复测](SINKHORN_RFC_HANDOFF.md#四卡单表更新与训练复测)**：框架版双融合改为 64 行归一化，八档单表设备更新中位耗时降低 10.9%～39.0%。实际训练里设备调用有优势，计入卸载后还没有稳定的整步提速。[执行图](SINKHORN_FUSED_IMPLEMENTATION.md#框架侧改了哪些地方) · [复测数据和补丁](validation/review-20261230-single/)

**2026-12-30 · [四卡长训练和表副本对照](SINKHORN_RFC_HANDOFF.md#四卡长训练和表副本对照)**：FSDPTurbo 内接入 Triton，Ascend C 作为[独立对照](validation/fsdp_ascendc/)保留。[360 步 loss 曲线](validation/review-20261230-triton/loss.png) · [两套实现的分工](SINKHORN_FUSED_IMPLEMENTATION.md#框架侧改了哪些地方) · [核对原始记录](validation/verify_triton_training.py)

**[动态分核实测](SINKHORN_RFC_HANDOFF.md#动态分核对照)**：相对官方 TileLang，四档负载下双融合 Ascend C 的单轮归一化 P50 降低 67%～80%，含六次跨卡求和的完整设备更新 P50 降低 6.68%～11.04%。[分核方法与舍入反例](SINKHORN_FUSED_IMPLEMENTATION.md#动态分核16-行和-256-行分别管什么) · [后续框架流水设计](SINKHORN_OVERLAP.md)。下方训练步时间来自动态分核前。

**2026-12-29 · [FSDPTurbo 四卡稀疏更新](SINKHORN_RFC_HANDOFF.md#fork-四卡卸载对照)**：只取本步梯度行；缺席行冻结，显式零梯度仍计算。六层双表跑 180 步，双融合·卸载均步 **130.29 ms**。对主仓 ActiveRowAdam 两次独立训练，loss 最大绝对差分别为 0.01091、0.01478。同一份梯度下，Ascend C 与官方 TileLang 核的 1,440 次表更新逐位一致。[框架双列图与第 7 行示例](SINKHORN_FUSED_IMPLEMENTATION.md#接入-fsdpturbo从查表到写回) · [离线复核](validation/verify_sparse_training.py)

[稀疏更新分段与全尺寸推算](SINKHORN_RFC_HANDOFF.md#稀疏分段与全尺寸推算)：按 V4.1-Flash 的真实哈希布局估算，8 × 4,096 个文本位置平均每卡每表约 7.13 万行。四卡回放这一行数，CPU 取行和写回约占分段总时间的 69%。

## 独立模拟实验

**主推双融合·不卸载。** 在显存不足时，候选方案是双融合·卸载（跨步流水）。两者可选择 TileLang 或手写 Ascend C。基线保留 DeepSeek 四类原核，并用 TileLang 优化了两处必要适配。

[**双列流程图和逐步讲解**](SINKHORN_FUSED_IMPLEMENTATION.md) · [**专家交流讲稿**](SINKHORN_BRIEFING.md) · [评审 RFC](RFC_SINKHORN_MOMENTUM.md) · [原始数据与复现](SINKHORN_RFC_HANDOFF.md)

**2026-12-26 · [FSDPTurbo 八卡完整模型验证](SINKHORN_RFC_HANDOFF.md#八卡完整模型启动验证)**：DeepSeek-V4.1-Flash 的 40 层双表配置在主干权重初始化时显存不足，完成 0 步。仅路由专家的 BF16 权重就需要 126.56 GiB/卡，超过 96 GiB。下方四卡数字来自六层缩比实验，不是完整模型的五组对比。

### 三种方案

| 固定名称 | 跨步保存 W/M | 更新实现 | 训练中的角色 |
|---|---|---|---|
| A 官方核·不卸载 | NPU 显存 | DeepSeek 四类原核＋两个 TileLang 适配核 | 对照基线 |
| B 双融合·不卸载 | NPU 显存 | 融合准备、重建方向、融合写回 | 主推 |
| C 双融合·卸载 | 主机内存 | 融合准备、重建方向、融合写回 | 容量候选，跨步流水 |

“官方核”说明四类计算核的来源。筛行和跨卡逻辑由项目提供；A 已用独立核计算初始行长度，并把最终方向之后的精度转换、减法、限幅和 FP8 写回合成一个核。三组都用行缩放屏蔽未过筛行。**基线不再保存整片 FP32 权重工作副本**，B 相对 A 少存的是初始方向和最终方向。

## 模拟实验四卡实测

[2026-12-25 主对照](SINKHORN_RFC_HANDOFF.md)：六层 PTB，双表，每卡每表 3,000,320 × 256，预热 6 步后连续计时 30 步，计入末步排空。下表是整步均值，显存是每卡框架已分配张量峰值，不是整卡占用。本轮四卡计时未观察到同卡其他进程，见[单核收益与整步波动](SINKHORN_RFC_HANDOFF.md#如何看共享机上的波动)。

| 方案 | TileLang 均步 | Ascend C 均步 | 单卡峰值 |
|---|---:|---:|---:|
| 官方核·不卸载 | 802.13 ms | — | 17.12 GB |
| 双融合·不卸载 | 735.25 ms | 734.05 ms | 11.27 GB |
| 双融合·卸载 | 932.15 ms | 936.37 ms | 7.43 GB |

**四卡、同为 TileLang**：A → B 稠密单表设备 P50 从 45.37 降到 11.60 ms，少 74.4%；六层双表每步少 66.88 ms（8.34%）。B → C 每卡再省 3.84 GB，均步多 196.90 ms。

B、C 的两种后端在中间五轮都每次搬入 16 行 G 和新 M，四级缓冲，一块调用一次向量函数，最多 16 行一起开方、求倒数。最终写回也把最多 16 行的系数一起算。准备阶段仍在块内逐行算 M、A 和长度。[从单表到双表，为什么节省的毫秒数不同](SINKHORN_RFC_HANDOFF.md#单表省下的时间怎样对应到整步)

## 阅读顺序

1. [跟着第 7 行走完一次训练](SINKHORN_WALKTHROUGH.md)：从 Attention 到查表、反向、梯度归并、裁剪与动量。补充：[模型图解](ENGRAM_EXPLAINED.md)。
2. [手算一张三行两列的表](SINKHORN_MOMENTUM.md#3-用一张三行两列的表走完一步) → [左右两列对照实现](SINKHORN_FUSED_IMPLEMENTATION.md)：分清官方核、项目适配和双融合。
3. [1/2/4 卡、激活行和两种后端](SINKHORN_RFC_HANDOFF.md) · [为什么 FP8 可能没变](SINKHORN_PRECISION.md) · [框架侧预取与 DDR 直读设计](SINKHORN_OVERLAP.md)。
4. [讲稿和追问](SINKHORN_BRIEFING.md) → [RFC](RFC_SINKHORN_MOMENTUM.md)：准备评审。查旧口径见[版本记录](HISTORY.md)。

## 实现入口

[共用更新接口](validation/sinkhorn_update.py) · [TileLang](validation/sinkhorn_tilelang_recompute.py) · [手写 Ascend C](validation/sinkhorn_ascendc.asc) · [编译与调用](validation/sinkhorn_ascendc.py) · [六层训练](validation/benchmark_sinkhorn_overlap.py)

框架实验用 `python3 -B validation/verify_sparse_training.py`，独立模拟实验用 `python3 -B validation/verify_sinkhorn_review.py`。历史脚本和数据保留原实验语义；复现本轮只使用[本轮命令](SINKHORN_RFC_HANDOFF.md#复现环境与命令)。
