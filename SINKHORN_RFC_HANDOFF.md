# SinkhornMomentum换机交接：只补卡数与等待归因

**状态（2026-12-23）**：[RFC草稿](RFC_SINKHORN_MOMENTUM.md)已写到主仓评审口径。原机排队已取消，没有遗留租约或待运行作业。新机器首先做同一租约、同软件栈、同输入的多卡分段实验。不要把旧机2卡与另一台机器4卡的差直接算成扩卡成本。无需重跑精度配方搜索。

可直接交给下一位Codex的任务：

> 在MadRose-P/engram的main上先读RFC_SINKHORN_MOMENTUM.md第3.5、4、7节和本文。按新服务器卡池规则，验证并运行validation/benchmark_sinkhorn_scaling.py，按固定全表和固定每卡两条线对比1/2/4个owner，保存P50/P95及逐rank原始样本。重点排查四卡层4首个标量归约17.3 ms的来源。只在同口径下回填RFC，按北京时间更新HISTORY.md并归档到本项目；不要向FSDPTurbo主仓发Issue或PR。2027-01-15合入截止不动。

## 哪些已经做完

- [三组同场对照](SINKHORN_PLACEMENT.md)：官方核·不卸载（A）、双融合·不卸载（B）、双融合·卸载（C），原始数据和短时间线已归档。默认主仓是ActiveRowAdam，A是同算法设备基线，不要写成主仓原版。
- [归约复核脚本](validation/audit_sinkhorn_rfc.py)读取仓内两个ZIP的原始SQLite库，以首个动量任务至最后一次写回为界。每段要求一次1元素和五次256元素SUM、同一计算流6次EVENT WAIT。前者和后者有重叠，不能相加。[原始复核](validation/sinkhorn_rfc_audit.json)的`traces`含6个更新窗口。旧四卡双融合·卸载层4：Stream 61，任务674463–674558，首个SUM 17.305 ms；同层官方核·卸载仅10.74 µs。两个方案来自不同录制时刻。
- 本轮CPU/Gloo用实际1/2/4个进程验证整表直接归一化与分片累计缩放两种数学写法。每组8类共24个用例：不等长、全零列、阈值等号、仅历史动量、空owner、全零、FP8跨量化间隔、混合未命中行。填充区放非零哨兵。检查掩码、新M、FP8字节、G不变、填充不改和归一化误差。后两类每组各19个坐标数值变化；CPU不提供任何NPU计时结论。可选复核命令：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -B validation/audit_sinkhorn_rfc.py --output /tmp/engram-rfc-recheck.json
```

## 新机器怎么跑

1. 确认仓库、当前用户及服务器规则，先读本机RULE或RULES和调度说明。以下命令只适用于提供相同卡池的机器。更换机器不要复用旧机卡号、地址、路径或租约。仅通过调度器启动，完成确认释放。
2. 需要能编译昇腾后端的TileLang、PyTorch、torch_npu、HCCL、Gloo及[TileKernels固定版](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18)。旧机为CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7、TileLang 0.1.16。保留新机实际版本、设备拓扑、CPU亲和性和NUMA策略。单表脚本不需要PTB、检查点或完整FSDPTurbo。将`TILEKERNELS_ROOT`设为含`tile_kernels/`的源码根目录，`OUT`设为新的可写目录。
3. 先用一次短运行排查设备编译和子组，正式运行按卡池允许的时长提交。四个进程中只有前P个执行该用例，其他进程在Gloo等待；每卡4个CPU核。不支持单卡HCCL时显式加`--skip-single`，只报2/4卡，将单卡列标为未测。

```bash
npu-run status
npu-run limits
export PYTHONPATH="$TILEKERNELS_ROOT:${PYTHONPATH:-}"
export TILELANG_DEFAULT_TARGET=ascend
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
npu-run submit 4 --minutes 8 -- torchrun --standalone --nproc-per-node=4 \
  validation/benchmark_sinkhorn_scaling.py --warmup 1 --repeats 2 --output "$OUT/smoke.json"
npu-run submit 4 --minutes 18 -- torchrun --standalone --nproc-per-node=4 \
  validation/benchmark_sinkhorn_scaling.py --warmup 5 --repeats 30 --output "$OUT/forward.json"
npu-run submit 4 --minutes 18 -- torchrun --standalone --nproc-per-node=4 \
  validation/benchmark_sinkhorn_scaling.py --warmup 5 --repeats 30 --reverse --output "$OUT/reverse.json"
```

每条命令独立申请租约，前一条通过再跑下一条。每轮内使用同一租约；若两轮物理卡或拓扑不同，分别列出，不直接合并。脚本已做语法检查，**尚未上NPU运行**。首次执行重点排查单卡HCCL组、Gloo可用性、编译和锁页内存；先确认`complete=true`，不能把中断时已落盘的部分用例当成完整结果。

## 实验矩阵和读数

| 问题 | P=1 | P=2 | P=4 |
|---|---:|---:|---:|
| 固定全表3,000,320行，每卡行数 | 3,000,320 | 1,500,160 | 750,080 |
| 固定每卡3,000,320行，全表行数 | 3,000,320 | 6,000,640 | 12,001,280 |

单卡用例共用，完整为5个形状。每750,080行一块，随机次序固定，450行新梯度、56,256行有历史动量且预期过筛，约0.06%与7.5%。重复相同块确保固定全表切分前输入一致，另有单列方向确保FP8有实际写回。均匀合成数据不模拟热点。首轮在计时外检查同P、同形状的三组W/M/掩码全量字节摘要、预期掩码、非零变化和主机刷新。不同P的FP32归约树可能不同，不能要求跨P全量字节天然一致。若校验失败，先定位，不能关闭断言只取计时。

- `ms`的每项先取参与rank中最大值，再统计P50/P95，`ranks`保留每卡原值和绑核。A/B只计已备好G的设备更新，C另外记录已归并CPU梯度散写、整片往返、刷新和总窗口。比较计算用各组`core`；C的`window`不能当作模型整步，也不能与A/B的`core`相减后声称是纯DMA。
- 单独的`allreduce_probe`是一次标量和五次向量的连续事件测试，包含下发、调度及同步影响。真实计算已包含通信，不再加一次探针时间。固定全表报告`T1/Tp`和`T1/(P×Tp)`；固定每卡报告`Tp−T1`和`Tp/T1`。没有单卡结果则以2卡为基线明确标注。
- 确认时间用NPU事件还是主机墙钟、采样次数、首编译是否剔除、拓扑是否一致。脚本用主机回放缓存，**不拿该进程的峰值作三组显存对比**。显存基线沿用独立的三组PTB训练。
- 若要确认17.3 ms的来源，另做双表真实PTB全rank短采集：在[PTB驱动](validation/validate_sinkhorn_ptb.py)的分段采集入口扩展到所有rank，分目录写出；记录每卡上一表CPU刷新完成、下一表H2D结束、动量完成、首次SUM起止与各轮SUM。校准跨机时钟或只比同rank相对时间。先复测自然到达，再加诊断屏障作对照，屏障运行不得混入性能样本。当前单表脚本有起点屏障，不能复现上一层迟到。
- 主仓核对基线为`45901e221b24f0748c7b6d7e2c2c60824ec94ec6`；核查[!592](https://gitcode.com/Ascend/FSDPTurbo/pull/592)状态后再讨论接入。PTB旧实验的依赖分支是`sparse/FSDPTurbo@9b22bb4`，与主仓不同。实际产品训练前还需VP副本、裁剪、零梯度、断点、冻结和量化策略的门禁。

把两轮JSON、命令、包版本、设备拓扑及复核表一起归档，新增记录写清“为什么测、怎么测、结论和限制”，避免覆盖既有记录。若换机优先完成NPU部分，不需要为CPU数学检查单独申请设备。
