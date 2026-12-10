# FP8 Engram SinkhornMomentum 本机验证

**建议把同事的 `9b22bb4` 作为后续开发基线。** 在两层 DeepSeek-V4.1 的连续训练中，双 NPU 的 DDR 更新与同配方、同量化格式的整表参考实现逐步对齐。选用 BF16 表和梯度作为参考时，三组小模型实验都出现了可测量的 loss 差距。如果用原报告的 100 ms 评估四卡全 DDR 更新，同事的 24 核配置和本次限核配置均有差距。[实现提交](https://gitcode.com/sparse/FSDPTurbo/tree/9b22bb4e929ba85b53a7713181630e83a61058fa) · [同事的验证报告](https://gitcode.com/sparse/FSDPTurbo/blob/bdf1ab024d877742c060c05b0b234e38bb73c644/reports/sinkhorn-fp8.md)

本机运行同事分支的专项测试，共 **63 项全部通过**（6 条依赖库警告）。另用 4 个 CPU/Gloo 进程通过该分支的 4 种行分片布局，覆盖不等长分片、空分片和跨副本通信组。第一次四卡申请遇到同一容器新获得的单卡租约，多卡启动失败。后续两轮分别核对四卡分配再运行，并已归还本次取得的两个四卡租约。下文统计取自成功完成的运行。

本篇中的“整表参考”来自同事的 FSDPTurbo 分支。后续还用 DeepSeek 官方 PyTorch 函数在 NPU 上作了独立对照，逐步比较了量化前方向和写回后的权重。[官方参考对照结果](SINKHORN_OFFICIAL_VALIDATION.md)

## 哪个基线、在什么时候对齐

本机使用同事分支中 FSDPTurbo 的 DeepSeek-V4.1 训练适配器、n-gram 哈希、Engram 门控、主机表查找和真实反向传播。模型随机初始化，两层、隐藏宽 32，在第二层放一张 2,048 行 × 256 列的 Engram 表，两个进程各负责连续的 1,024 行。主干及其前反向在 CPU 上运行，两个副本同步主干梯度，各自用 AdamW 更新主干。被测路径在两张 950DT 上调用 `SinkhornDDRWorkspace.step_`，通过 HCCL 完成行分片间的归约。参考路径将各分片拼回整表，在 CPU 上按公式直接计算。两条轨迹各自反向、维护动量、更新权重，并将写回的权重交给下一步查表。这样能定位优化器引起的差异。[训练脚本](validation/compare_sinkhorn_training.py)

测试脚本将主机查表模块返回的稀疏行梯度归并、按全局批量平均，再展开到本地稠密表。FP8 路径使用单位 scale 的 E4M3FN 存 W/G，FP32 存 M。为了沿用现有查表接口，下一步前向从持久化的 FP8 表解码到 BF16 查表缓冲。两条轨迹使用相同学习率和超参数，表的 β=0.9、τ=0.01、ε=1e-8、K=5、η=0.001、γ=0.18。比较 BF16 时，初始权重仍取完全相同、可由 FP8 表示的数值，随后的 W 和 G 均改用 BF16 保存。测试脚本承担了这个接入过程，生产训练器中的梯度裁剪、检查点、稠密梯度准备时间及端到端吞吐仍待验证。

每步两进程各取 2 条、长 16 的合成 token 序列，计算 60 个下一 token 的平均交叉熵。训练批次逐步更换，固定评估批次来自独立随机数流，亦有 60 个目标。表中“训练”表示该步**写回前**的 loss，“验证”表示**写回后**的固定批次 loss。32 步共 1,920 个训练目标。这个规模适合查误差首次出现的位置，推广到预训练质量需要更多 token 和真实验证语料。

| 步 | 训练 loss，FP8 整表 / 双 NPU | 验证 loss，FP8 整表 / 双 NPU | 本步实际改变的 FP8 权重字节数 |
|---:|---:|---:|---:|
| 1 | 4.773792 / 4.773792 | 4.630267 / 4.630267 | 15 |
| 8 | 4.296492 / 4.296492 | 4.559942 / 4.559942 | 175 |
| 16 | 4.522580 / 4.522580 | 4.455049 / 4.455049 | 261 |
| 32 | 4.325561 / 4.325561 | 4.146051 / 4.146051 | 567 |

随机种子 1541。在输出舍入之前，两个 rank 的全部 32 步都满足训练及验证 loss 差为 0、FP8 权重差异字节数为 0、FP32 动量最大绝对误差为 0、保留掩码差异行数为 0。每步全表实际改变 15 至 580 个字节。用同事的 CPU 分片入口替换双 NPU 工作区，也得到相同的逐步结果。原始 CSV 汇总时对两 rank 等 token 加权，差异计数求和，动量误差取最大。[逐步数据](validation/training_steps.csv)

### 把 BF16 作为精度基线

只改变 Engram 的 W/G 存储格式，使用 CPU 分片 FP8 与整表 BF16 跑三个初始化种子。三组共享批次顺序和评估数据。种子 1541 的 CPU FP8 轨迹已由上面的双 NPU 独立复现。

| 初始化种子 | 第 32 步后 BF16 验证 loss | 第 32 步后 FP8 验证 loss | FP8 减 BF16 |
|---:|---:|---:|---:|
| 1541 | 4.095095 | 4.146051 | +0.050956 |
| 1542 | 4.161103 | 4.218337 | +0.057233 |
| 1543 | 4.119404 | 4.181724 | +0.062320 |

差异在第一次更新时已经可见。以 1541 为例，两条轨迹的第 1 步训练 loss 相等，更新后 BF16 验证 loss 为 4.629661、FP8 为 4.630267，掩码相差 218 行。进入第一次更新前，原始稠密梯度有 57,600 个非零元素，转成单位 scale FP8 后只剩 15 个。将全部 32 步的非零数分别求和，转换后保留比例为 **0.355%**。E4M3FN 最小正数为 $2^{-9}$，幅值小于 $2^{-10}$ 的梯度就会舍入为零。这同时解释了为何逐字节对齐 FP8 参考仍能伴随 BF16 loss 差距。这里 W、G 的精度同时变化，无法把全部差距归因于其中一个。目标训练中的梯度尺度、损失归约方式和 FP8 scale 会影响这一结果。[逐步数据](validation/training_steps.csv)

## 同尺寸四卡性能

每个 rank 更新 3,000,000 × 256，全局 12,000,000 行。W/G 常驻页锁定 DDR，M 常驻 FP32 DDR。块长 131,072，随机种子 1541 加 rank。预热 5 步，每组采样 30 步。本机将基准限为**每 rank 4 个 CPU、四 rank 合计 16 个**。主结果按本机 `npu-smi info -t topo` 报告的亲和范围选择互不重叠的 CPU，并用 `numactl` 绑定内存节点。硬件为 Ascend 950DT，PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7、Triton Ascend 3.6.0.post2。

每个样本恢复同一个初态，从 G 已就绪开始，到跨卡归约、权重和动量写回及设备同步结束。主机初始化、梯度归并、模型前反向和起始屏障在计时区间外。每个样本取四 rank 耗时最大值，再求中位数和最近秩 P95。重复采样衡量耗时，上一节的连续训练衡量跨步累积误差。[上游基准](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/tools/benchmark_sinkhorn_momentum.py) · [本机每步四个 rank 的纳秒值](validation/benchmark_steps.csv)

| 数据来源及初始 W 标准差 | CPU/rank | 样本 | P50 ms | P95 ms | 最大 ms | ≤100 ms | 单 rank HBM 峰值 GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 本机，1.0，与原基准输入分布一致 | 4 | 30 | 187.387 | 202.896 | 258.757 | 0 | 6.965 |
| 本机，0.02，接近训练代码的表初始化 | 4 | 30 | 206.776 | 211.651 | 212.084 | 0 | 7.001 |
| 同事报告，1.0 | 24 | 90 | 103.800 | 106.891 | 115.344 | 0 | 6.965 |

本机两组在同一四卡租约下运行，使用同样的绑核、M 和 G 随机分布。把 W 标准差从 1.0 改为 0.02，P50 增加 19.389 ms，约 10.3%。这里 G 和初始 M 仍为稠密随机数据。实际训练中它们可以非常稀疏。此前另一组每 rank 同样限 4 个 CPU 的测量未按设备拓扑绑内存，两个尺度的 P50/P95 分别为 204.333/208.894 ms 和 238.122/242.040 ms，CSV 中标为 `initial`。设备组合也有变化，两组之间的时间差不能单独归因于 NUMA。本次没有独立复跑每 rank 24 核的配置，同事报告的 90 个原始最慢 rank 耗时可以独立复算。[同事的原始计时](https://gitcode.com/sparse/FSDPTurbo/blob/bdf1ab024d877742c060c05b0b234e38bb73c644/reports/sinkhorn-fp8.md)

## 一次更新怎样执行

1. **权重、梯度和动量。** 调用方持有连续、互不重叠的本地 W、G、M。W/G 为单位 scale 的 FP8，M 为 FP32。工作区专用于宽 256、β=0.9 的路径，按本 rank 的最大行数预分配设备缓冲。每块约 30% 的行由主机 C++ 助手解码 G，写回动量、计算候选方向 A，再把 A 传到设备。其余行把旧 M 和 G 上传给 NPU，设备可合并动量、方向、行范数及第一次归一化，新的 M 异步写回。CPU 与 NPU 更新互不重叠的行。新 M 会跨步保留，即使该行本步未通过阈值。[工作区](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/ddr.py) · [CPU 助手](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/engram_sinkhorn_host.cpp)
2. **阈值与跨卡列归一化。** 分片组先合计有效行数、行范数之和，得到全表平均长度。真实零行计入，物理填充排除。每个 rank 用同一个阈值生成本地掩码。行分片拥有完整的 256 维向量，所以行范数在本地算；每列的行分散在各卡，每个 rank 先沿本地行求 256 个平方和，再对这 256 个 FP32 数做 SUM all-reduce，得到全表各列平方和。各卡取平方根、加 ε、求倒数，并在下次行归一化时乘入。例如一列在两卡的局部平方和为 9 和 16，那么两卡共享的列因子都是 $1/(5+\varepsilon)$。K=5 对应行、列、行、列、行，共两次列向量归约，每次数学载荷 1,024 字节，另有前面的标量统计。若第一轮预先累计的列统计包括后来被屏蔽的行，就清掉相应行并重算本地列平方和。[分片与归约](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/ddr.py#L233)
3. **量化写回为何受 W 的尺度影响。** 最后一次行归一化后，更新量乘以 $\eta\gamma\sqrt{256}$。若一行所有分量的更新幅值均小于 $0.99\times 2^{-10}$ 且数值检查通过，普通有限非零 FP8 权重舍入后会落回原编码。CPU 同时扫描权重中的特殊编码，包括正零、负零和 NaN 编码。设备处理可能改变的整行及扫描出的候选位置。候选缓冲溢出或风险行过多时，走全块稠密权重读写。权重本来就接近零时，FP8 零编码更常见，快路径适用范围会缩小。本机用同一 C++ 助手单独扫描 32,768 × 256 个元素，候选容量 32,768。标准差 1.0 时找到 6,547 个候选；标准差 0.02 时共有 325,929 个，扫描返回溢出标记。这直接验证了切换分支的条件，两组整步耗时还包括其他算子和通信。[风险判定和量化](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/engram_sinkhorn_triton.py#L343) · [写回分支](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/fsdp_turbo/ops/engram_sinkhorn/ddr.py#L127)
4. **返回后能读到什么。** 工作区等待异步写回完成，调用方可立即在 CPU 读取更新后的 W、M 以及有效行的布尔掩码。实际接入训练时，下一次查表必须读到这份 W。用每步的独立前向、反向和下一步 loss 来验证，就能覆盖只在首次调用或最后一次读取时看不出的错误。[接口说明](https://gitcode.com/sparse/FSDPTurbo/blob/9b22bb4e929ba85b53a7713181630e83a61058fa/docs/zh/features/engram_sinkhorn.md)

## 对后续开发的判断

**可直接复用的部分是分片公式、列归约和同步写回。** 小模型中已经有同精度、连续多步、包含实际参数变化的证据。向 10T 推进之前，最值得取得的两个量是目标配置下非零梯度转 FP8 的保留比例，以及优化器占训练整步的时间。如果要求与 BF16 的训练质量接近，先在代表性梯度和真实语料上拆开 W 与 G 的精度影响，比较 G 的量化尺度。若 100 ms 是全 DDR 的硬指标，则本机限核和原报告两种资源配置都还有优化需求。若目标只约束训练吞吐，是否继续优化应取决于端到端计时和实际可用的 CPU 核数。

## 复现

在项目根目录令 `FSDP` 指向上文提交的本地检出，按上游文档编译主机助手。NPU 命令放在已核对卡数的 `npu-run` 租约中运行。CPU 侧限制 OpenMP/BLAS 线程数为 1。第一条命令使用两卡，第二条命令在 CPU 上运行，第三条命令使用四卡以及每 rank 四个 CPU。四卡基准的 W 标准差默认 1.0，另设 `ENGRAM_BENCH_W_STD=0.02` 即可复现小尺度一组。[限核基准入口](validation/benchmark_sinkhorn_local.py)

```bash
export FSDP="$PWD/ref/FSDPTurbo-sinkhorn"
export PYTHONPATH="$FSDP:$FSDP/tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=passive OMP_PROC_BIND=false GLOO_SOCKET_IFNAME=lo
npu-run run --cards 2 -- torchrun --standalone --nproc-per-node=2 validation/compare_sinkhorn_training.py --backend ddr --csv /tmp/paired.csv
torchrun --standalone --nproc-per-node=2 validation/compare_sinkhorn_training.py --reference-dtype bf16 --seed 1541 --csv /tmp/bf16.csv
npu-run run --cards 4 -- torchrun --standalone --nproc-per-node=4 validation/benchmark_sinkhorn_local.py --ddr-workspace --rows 3000000 --warmup 5 --repeats 30
```
