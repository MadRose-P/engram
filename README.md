# Engram 训练卸载

本项目研究在昇腾 NPU 上训练 DeepSeek-V4.1-Flash 时，如何把 Engram 记忆表和优化器状态放在主机内存里。我们关心这样能省下多少设备显存，以及取数、传输梯度和更新权重分别需要多少时间。

**已在两张昇腾 NPU 上跑通了带 Engram 主机卸载的小规模训练。** 后续计划基于 FSDPTurbo 的 `opt/engram-optimizer` 分支，在相同输入下比较不同更新方式的数值结果、峰值内存和完整训练步耗时。[训练代码分支](https://gitcode.com/wangqin01/FSDPTurbo/tree/opt/engram-optimizer)

## 阅读顺序

1. 用「南京长江大桥」理解加入 Engram 前后模型怎样预测下一个词，再用一张小表走完一步卸载训练。[Engram 原理与训练卸载](ENGRAM_EXPLAINED.md)
2. 对照 FSDPTurbo 的代码入口、带教分支的改动和四卡示例配置。[训练代码笔记](CODE_NOTES.md)
3. 从一张三行两列的表推导完整的 Engram 参数更新，对照官方和社区实现。[SinkhornMomentum 公式、源码与测试](SINKHORN_MOMENTUM.md)
