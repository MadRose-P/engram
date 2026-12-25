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

[2026-12-25 主对照](SINKHORN_RFC_HANDOFF.md)：六层 PTB，双表，每卡每表 3,000,320 × 256，预热 6 步后连续计时 30 步，计入末步排空。下表是整步均值，显存是每卡框架已分配张量峰值，不是整卡占用。共享机上三轮均曾记录到同卡进程，主表用第一个完整窗口，另见[三轮实测](SINKHORN_RFC_HANDOFF.md#如何看共享机上的波动)。

| 方案 | TileLang 均步 | Ascend C 均步 | 单卡峰值 |
|---|---:|---:|---:|
| 官方核·不卸载 | 806.77 ms | — | 17.12 GB |
| 双融合·不卸载 | 739.62 ms | 739.61 ms | 11.27 GB |
| 双融合·卸载 | 934.95 ms | 940.08 ms | 7.43 GB |

**四卡、同为 TileLang**：A → B 稠密单表设备 P50 从 44.99 降到 12.08 ms，少 73.2%；六层双表每步少 67.15 ms（8.32%）。B → C 每卡再省 3.84 GB，均步多 195.34 ms。

B、C 的两种后端在中间五轮都每次搬入 16 行 G 和新 M，四级缓冲，一块调用一次向量函数，最多 16 行一起开方、求倒数。官方核逐行读取初始方向矩阵 A。[从单表到双表，为什么节省的毫秒数不同](SINKHORN_RFC_HANDOFF.md#单表省下的时间怎样对应到整步)

## 阅读顺序

1. [跟着第 7 行走完一次训练](SINKHORN_WALKTHROUGH.md)：从 Attention 到查表、反向、梯度归并、裁剪与动量。补充：[模型图解](ENGRAM_EXPLAINED.md)。
2. [手算一张三行两列的表](SINKHORN_MOMENTUM.md#3-用一张三行两列的表走完一步) → [左右两列对照实现](SINKHORN_FUSED_IMPLEMENTATION.md)：分清官方核、项目适配和双融合。
3. [1/2/4 卡、激活行和两种后端](SINKHORN_RFC_HANDOFF.md) · [为什么 FP8 可能没变](SINKHORN_PRECISION.md) · [跨步流水](SINKHORN_OVERLAP.md)。
4. [讲稿和追问](SINKHORN_BRIEFING.md) → [RFC](RFC_SINKHORN_MOMENTUM.md)：准备评审。查旧口径见[版本记录](HISTORY.md)。

## 实现入口

[共用更新接口](validation/sinkhorn_update.py) · [TileLang](validation/sinkhorn_tilelang_recompute.py) · [手写 Ascend C](validation/sinkhorn_ascendc.asc) · [编译与调用](validation/sinkhorn_ascendc.py) · [六层训练](validation/benchmark_sinkhorn_overlap.py)

用 `python3 -B validation/verify_sinkhorn_review.py` 离线复核当前记录。历史脚本和数据保留原实验语义；复现本轮只使用[本轮命令](SINKHORN_RFC_HANDOFF.md#复现环境与命令)。
