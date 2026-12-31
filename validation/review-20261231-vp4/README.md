# 四卡验证记录：2026-12-31

本目录归档四卡复算、设备行数分布测试、训练内求和计时和无标记训练复测。记录来自当日上午和下午；`windows.json`逐组记录实际卡号、第6步到第90步的墙钟窗口，以及监测到的同卡并发进程。机器当时的 `npu-run status`和 `npu-run pool`均报告服务不可达，因此沿用本机规则：只在启动前确认整组卡空闲，并在运行中检测其他进程；不终止他人任务。

| 文件 | 主要内容 | 状态 |
|---|---|---|
| `balance.json` | 固定总行数下，四种卡间负载分布的DeepSeek与双融合设备更新对照，40次配对运行 | 完成，更新结果逐位相同 |
| `tr_replay2.json` | 同一份已裁剪梯度下，DeepSeek参考计算和双融合训练更新对照 | 完成，720个表分片检查通过 |
| `ds_collectives.json`、`tr_collectives.json` | 两张表各自六次求和到达和结束时间 | 完成，两个物理卡组不同，不作跨实现通信性能结论 |
| `ds_parts.json`、`tr_parts.json` | CPU取行、传输、设备调用、选值回传、CPU写回分段 | 窗口内检测到同卡并发，只留档、不作性能结论 |
| `ds_plain1.json`、`ds_plain2.json` | DeepSeek无标记训练首轮和同卡组复测 | 复测窗口检测到并发，只作为污染轨迹记录 |
| `tr_plain1b.json`、`tr_plain2.json` | 双融合Triton无标记训练首轮和复测 | 两窗口均未检测到同卡并发；不同物理卡组 |
| `windows.json` | 训练窗口、卡号和并发检测 | 供离线验证器筛选 |

要重新计算结果并检查配置、输入摘要、逐卡行数、训练loss、同梯度更新差异和窗口污染标记，在仓库根目录运行：

```bash
python3 -B validation/verify_vp4_review.py
```

日志原件、队列尝试和失败启动记录留在机器本地的 `/home/p00977886/engram-a5/four-dec31/`，本仓只收录通过JSON检查且能用于离线复核的运行记录。

下午补测：`paired_adam_ds_tr.json` 为三方同梯度诊断（--compare-adam），`tr_probe.json` 为首尾计时（--timing probe），`adam_retry.json` 和 `ds_base.json` 为不同卡组的正常训练。运行日志仅在本机归档。三方诊断的每个数组首项为两表更新时间，另两项若存在，依次对应两次设备调用，均为毫秒。只比较统计窗口内没有观察到同卡并发的性能结果。
