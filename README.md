# Engram · SinkhornMomentum

**主推双融合·不卸载。** 在显存不足时，候选方案是双融合·卸载（跨步流水）。两者可选择 TileLang 或手写 Ascend C。基线保留 DeepSeek 四类原核，并用 TileLang 优化了两处必要适配。

[**双列流程图和逐步讲解**](SINKHORN_FUSED_IMPLEMENTATION.md) · [**专家交流讲稿**](SINKHORN_BRIEFING.md) · [评审 RFC](RFC_SINKHORN_MOMENTUM.md) · [原始数据与复现](SINKHORN_RFC_HANDOFF.md)

## 三种方案

| 固定名称 | 跨步保存 W/M | 更新实现 | 训练中的角色 |
|---|---|---|---|
| A 官方核·不卸载 | NPU 显存 | DeepSeek 四类原核＋两个 TileLang 适配核 | 对照基线 |
| B 双融合·不卸载 | NPU 显存 | 融合准备、重建方向、融合写回 | 主推 |
| C 双融合·卸载 | 主机内存 | 融合准备、重建方向、融合写回 | 容量候选，跨步流水 |

“官方核”说明四类计算核的来源。筛行和跨卡逻辑由项目提供；A 已用独立核计算初始行长度，并把最终方向之后的精度转换、减法、限幅和 FP8 写回合成一个核。三组都用行缩放屏蔽未过筛行。**基线不再保存整片 FP32 权重工作副本**，B 相对 A 少存的是初始方向和最终方向。

## 四卡实测

[2026-12-24 主对照](SINKHORN_RFC_HANDOFF.md)：六层 PTB，双表，每卡每表 3,000,320 × 256，预热 6 步后连续计时 30 步，计入末步排空。下表是整步均值，显存是每卡框架已分配张量峰值，不是整卡占用。

| 方案 | TileLang 均步 | Ascend C 均步 | 单卡峰值 |
|---|---:|---:|---:|
| 官方核·不卸载 | 805.12 ms | — | 17.12 GB |
| 双融合·不卸载 | 793.09 ms | 792.16 ms | 11.27 GB |
| 双融合·卸载 | 983.23 ms | 984.75 ms | 7.43 GB |

**只换更新实现**：同为 TileLang，四卡稠密单表设备 P50 从 45.38 到 39.13 ms（少 13.8%），六层双表整步均值少 1.49%。**再卸载**：每卡整步峰值再少 3.84 GB，均步多 190.14 ms。

主对照将中间五轮的搬运粒度对齐。另测 Ascend C 每块搬 16 行时，B 降至 749.19 ms/步。这个变化还涉及缓冲级数和片上复用，不能算成换语言的收益。[访存对照](SINKHORN_RFC_HANDOFF.md#单独看访存安排)

## 阅读顺序

1. [跟着第 7 行走完一次训练](SINKHORN_WALKTHROUGH.md)：从 Attention 到查表、反向、梯度归并、裁剪与动量。补充：[模型图解](ENGRAM_EXPLAINED.md)。
2. [手算一张三行两列的表](SINKHORN_MOMENTUM.md#3-用一张三行两列的表走完一步) → [左右两列对照实现](SINKHORN_FUSED_IMPLEMENTATION.md)：分清官方核、项目适配和双融合。
3. [1/2/4 卡、激活行和两种后端](SINKHORN_RFC_HANDOFF.md) · [为什么 FP8 可能没变](SINKHORN_PRECISION.md) · [跨步流水](SINKHORN_OVERLAP.md)。
4. [讲稿和追问](SINKHORN_BRIEFING.md) → [RFC](RFC_SINKHORN_MOMENTUM.md)：准备评审。查旧口径见[版本记录](HISTORY.md)。

## 实现入口

[共用更新接口](validation/sinkhorn_update.py) · [TileLang](validation/sinkhorn_tilelang_recompute.py) · [手写 Ascend C](validation/sinkhorn_ascendc.asc) · [编译与调用](validation/sinkhorn_ascendc.py) · [六层训练](validation/benchmark_sinkhorn_overlap.py)

用 `python3 -B validation/verify_sinkhorn_review.py` 离线复核当前记录。历史脚本和数据保留原实验语义；复现本轮只使用[本轮命令](SINKHORN_RFC_HANDOFF.md#复现环境与命令)。
