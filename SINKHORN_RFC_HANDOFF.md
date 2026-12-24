# SinkhornMomentum评审实验与复现

[返回RFC](RFC_SINKHORN_MOMENTUM.md) · [逐步与逐卡原始数据](validation/rfc-20261223) · [仅用Python标准库复核](validation/summarize_sinkhorn_rfc.py)

2026-12-23 在新机完成。以下统一使用[四种方案](README.md#四种方案)中的 A、B、C；C 固定为串行卸载。三组使用相同输入、初始状态、表学习率和量化规则。先看同一卡数下哪一列变了，再读耗时。不了解分片和查表副本时，先看[第 7 行的例子](SINKHORN_WALKTHROUGH.md)。

| 六层 PTB 的动作 | A 官方核·不卸载 | B 双融合·不卸载 | C 双融合·卸载 |
|---|---|---|---|
| 两步之间 W/M 放在哪 | NPU 显存（HBM） | NPU 显存（HBM） | 主机内存（DDR） |
| 前向怎么读一行 | NPU 取 FP8 行转 BF16 | NPU 取 FP8 行转 BF16 | CPU 取 BF16 查表副本 |
| 持有者怎么合并梯度 | NPU 按行累加 FP32 | NPU 按行累加 FP32 | CPU 按行累加 FP32 |
| 送入更新核的 G | NPU 上的 BF16 稠密分片 | NPU 上的 BF16 稠密分片 | NPU 上的 BF16 稠密分片 |
| 更新核 | DeepSeek 四类核＋调用端写回 | 融合准备＋重建方向＋融合写回 | 融合准备＋重建方向＋融合写回 |
| 每表跨卡求和 | 1 次标量＋5 次列向量 | 1 次标量＋5 次列向量 | 1 次标量＋5 次列向量 |
| 最终权重 | FP32 减法、限幅、单位尺度 FP8 | FP32 减法、限幅、单位尺度 FP8 | FP32 减法、限幅、单位尺度 FP8 |
| 更新时 W/M 搬运 | 无 | 无 | 每表整片往返 |
| 主机查表副本刷新 | 无 | 无 | CPU 按过筛行刷新 |

**读表方法。** A → B 隔离更新实现；B → C 同时改变状态放置、查表、梯度合并、搬运与刷新。三者都用项目调用端组织跨卡求和和确定写回规则。只有四类设备核来自 DeepSeek，不能把 A 当成官方完整训练器。

![四卡PTB的显存和耗时取舍，以及第二张表首个归约的到达差与同步等待](validation/rfc-20261223/review.png)

## 双表整步

六层、宽256、层索引1和4；从检查点层1和14解码到单位尺度E4M3FN。每卡每表3,000,320行，G为BF16，M为FP32。每卡4条序列、长度128；P=1/2/4分别为512/1,024/2,048个全局目标词。物理表长也随P变化，所以只在同一P内归因A→B和B→C。全部结果均为新机实测，[旧机24步结果](SINKHORN_PLACEMENT.md)单独保存。

[单卡原始记录](validation/rfc-20261223/ptb1.json) · [双卡](validation/rfc-20261223/ptb2.json) · [四卡](validation/rfc-20261223/ptb4.json) · [对照驱动](validation/compare_sinkhorn_placement.py)

| P | 方案 | 两表更新P50/P95 ms | 整步P50/P95 ms | 第一轮/第二轮整步P50 ms | 全局目标词/s | 张量峰值/预留峰值/整卡采样最大 GB |
|---:|---|---:|---:|---:|---:|---:|
| 1 | A 官方核·不卸载 | 103.24 / 103.29 | 806.64 / 825.09 | 810.20 / 802.43 | 633.8 | 20.225 / 20.495 / 21.475 |
| 1 | B 双融合·不卸载 | 77.94 / 77.99 | 782.39 / 795.86 | 782.39 / 782.06 | 654.4 | 11.259 / 11.346 / 12.325 |
| 1 | C 双融合·卸载 | 422.01 / 434.54 | 1132.63 / 1151.20 | 1131.32 / 1133.13 | 452.4 | 7.153 / 7.437 / 8.416 |
| 2 | A 官方核·不卸载 | 103.48 / 103.56 | 821.88 / 834.41 | 825.91 / 815.79 | 1,247.2 | 20.227 / 20.493 / 21.930 |
| 2 | B 双融合·不卸载 | 78.11 / 78.22 | 791.56 / 802.16 | 790.70 / 792.91 | 1,293.0 | 11.259 / 11.346 / 12.782 |
| 2 | C 双融合·卸载 | 425.97 / 441.86 | 1146.84 / 1166.79 | 1149.71 / 1145.47 | 893.8 | 7.156 / 7.434 / 8.871 |
| 4 | A 官方核·不卸载 | 104.45 / 104.51 | 833.35 / 845.87 | 834.30 / 832.64 | 2,457.8 | 20.228 / 20.495 / 21.948 |
| 4 | B 双融合·不卸载 | 78.39 / 78.46 | 801.80 / 813.76 | 802.69 / 801.02 | 2,551.3 | 11.259 / 11.346 / 12.798 |
| 4 | C 双融合·卸载 | 459.31 / 471.34 | 1191.39 / 1207.90 | 1193.14 / 1189.58 | 1,719.1 | 7.153 / 7.434 / 8.887 |

- **第一轮（A→B→C）、第二轮（C→B→A）**是六次独立训练的启动顺序，每次都有完整前向、反向和更新。把开头和结尾的 A、C 对调，是为了观察先跑和后跑时的波动；B 两次都居中，只能观察重复性，无法排除所有顺序效应。每次重建相同模型及数据，36步去掉前6步。单步先取最慢rank，合并两轮60个样本，P50取中位数，P95取升序第57项；吞吐为总目标数除以累计墙钟。更新从梯度就绪到两表同步，C含回传和刷新；整步还含查表、前反向、梯度路由与主干AdamW。相同P下六次运行的36个loss、末步各rank的主干及两表W/M/掩码摘要全部一致。
- 显存单位10⁹字节。前两项是计时步框架峰值；整卡值另跑第37步，每卡约2 ms轮询一次设备总量减空闲量，取所有采样中的最大值。包含运行时等其他分配，可能漏过瞬时峰值。校验、整卡采样、等待诊断均不进性能统计。
- 单卡因验证分支的原生分片构造要求EP>1，测试驱动仅为一槽Torch主机表创建本地存储，沿用其查表、反向和单进程HCCL调用。双卡、四卡调用原始分片构造。单卡对照不代表上游已开放单卡训练入口。
- [首次编译日志摘录](validation/rfc-20261223/jit.log)：空缓存短测依次编译4个官方核和3个自研核，首条开始到末条结束约49秒（含间隙，不是纯编译耗时）。正式测试复用缓存；四卡首次运行A/B/C的第1步分别为1,780.20/942.18/1,194.85 ms，含首次执行开销，不能当作稳定态。

## 单表扩卡与峰值

[形状扫描第一轮](validation/rfc-20261223/forward.json) · [形状扫描第二轮](validation/rfc-20261223/reverse.json) · [扩卡驱动](validation/benchmark_sinkhorn_scaling.py) · [独立稠密对照](validation/rfc-20261223/dense.json)

这里的两轮换的是**测试形状的顺序**，与上面的六次 PTB 训练分开。形状用「卡数 × 每卡行数」表示。第一轮是 1×3,000,320 → 2×1,500,160 → 4×750,080 → 4×3,000,320 → 2×3,000,320；第二轮从最后一种形状开始，依次倒过来。文件名 `forward.json`、`reverse.json` 对应这两轮；这是单表回放，没有模型前向或反向。

- **固定全表**：看 1×3,000,320、2×1,500,160、4×750,080。把同一张表分给更多卡，每卡处理更少行。
- **固定每卡**：看 1×3,000,320、2×3,000,320、4×3,000,320。每卡行数不变，整表随卡数扩大。两种读法共用同一个单卡起点。

同四张卡上以Gloo协调进程，前P个rank用独立HCCL组。每750,080行中，450行有新梯度、56,256行有历史动量，末256个活跃行使用单位阵方向，确保有数值变化。固定全表重复四个相同块后再切分；固定每卡时每卡四块。每个形状预热5轮，计30轮，同一形状内交替按 A→B→C 和 C→B→A 计时。下表为各自30次的P50/P95；时间单位ms。

| 形状扫描 | P | 每卡行数 | A设备 | B设备 | C设备 | C完整窗口 | 独立六次归约探针 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 第一轮 | 1 | 3,000,320 | 52.11 / 52.21 | 39.10 / 39.15 | 38.92 / 38.94 | 279.39 / 300.14 | 0.25 / 0.35 |
| 第一轮 | 2 | 1,500,160 | 26.27 / 26.49 | 19.86 / 20.14 | 19.80 / 20.95 | 144.58 / 158.85 | 0.59 / 0.72 |
| 第一轮 | 4 | 750,080 | 13.43 / 13.69 | 10.19 / 10.47 | 10.51 / 10.91 | 79.82 / 80.79 | 0.69 / 0.87 |
| 第一轮 | 4 | 3,000,320 | 52.41 / 52.68 | 39.28 / 39.62 | 40.67 / 41.80 | 310.81 / 315.70 | 0.73 / 0.87 |
| 第一轮 | 2 | 3,000,320 | 52.26 / 52.50 | 39.32 / 39.64 | 39.22 / 39.74 | 285.13 / 318.57 | 0.62 / 0.94 |
| 第二轮 | 2 | 3,000,320 | 52.30 / 52.53 | 39.28 / 39.55 | 39.16 / 39.61 | 285.99 / 287.40 | 0.65 / 0.78 |
| 第二轮 | 4 | 3,000,320 | 52.36 / 52.67 | 39.32 / 39.57 | 41.35 / 42.45 | 309.92 / 313.26 | 0.68 / 0.89 |
| 第二轮 | 4 | 750,080 | 13.49 / 13.77 | 10.19 / 10.62 | 10.70 / 11.24 | 80.43 / 81.41 | 0.74 / 1.23 |
| 第二轮 | 2 | 1,500,160 | 26.29 / 26.65 | 19.85 / 20.19 | 19.85 / 20.89 | 143.20 / 147.24 | 0.64 / 0.86 |
| 第二轮 | 1 | 3,000,320 | 51.96 / 52.00 | 39.11 / 39.16 | 38.95 / 38.97 | 278.28 / 280.23 | 0.20 / 0.32 |

A/B/C的设备段用NPU事件计时，含真实计算中的归约。C完整窗口用主机单调时钟，从已归并的CPU梯度构建稠密G开始，到H2D、更新、D2H、刷新BF16副本和同步全部完成为止。最后一列仅对一次标量和五次256元素SUM连续打点，不与设备段相加。每项逐次取参与rank的最大值，再统计分位数。固定全表的加速比为T₁/Tₚ，效率再除以P；固定每卡报告Tₚ−T₁和Tₚ/T₁。聚合时用各rank原始值；脚本另存的FP32归约结果在末位可能有舍入。

独立稠密对照用原生BF16随机梯度，每313行屏蔽一行，W/M与G都驻留设备，不同时保留三组回放缓存。四卡每卡3,000,320行，预热5次、正式30次，主机计时含同步；A→B更新P50/P95从52.376/52.639降至39.409/39.728 ms，单卡allocated峰值从14.651降至5.421 GB。计时后另做逐元素比较，3,072,327,680个权重字节差异为0，动量最大绝对差和掩码差异也为0。这个6 GB判断只适用于单表张量。

## FP8写回与等待归因

[双卡写回](validation/rfc-20261223/wb2.json) · [四卡写回](validation/rfc-20261223/wb4.json) · [四卡等待](validation/rfc-20261223/wait4.json) · [诊断脚本](validation/diagnose_sinkhorn_ptb.py) · [更长的同梯度比较](SINKHORN_LIVE_UPDATES.md)

- 写回：A/B/C分别重建初态并独立训练，步长0.00018和0.00045各跑一组。每步检查loss及两张表每个rank的旧W、G、新W、新M、掩码摘要。改变元素按新旧解码数值比较，字节另计。A在裁剪、转FP8前直接比较减法结果和旧W，C刷新后全量核对查表副本。默认配方双卡两步、四卡三步分别有1,761、5,052次字节变化，均为正负零，数值变化均为0。放大步长后首步变化1,461/2,876行，所有步骤均产生真实变化，三组一致。
- 等待：四卡C从相同初态分别自然执行和在每张表首个SUM前加屏障。用计算流事件夹住6次归约，用同一主机的单调时钟记录各卡每张表开始和刷新结束。对第7–36步，估计到达时刻为表开始时间加本卡H2D和首个SUM前准备耗时；逐步对4卡取极差。此估计没有把归约耗时加进到达时间。层4自然到达差P50为16.74 ms，屏障组同步前仍有17.95 ms。两轮首次SUM的最慢卡P50分别为16.77和0.37 ms；屏障组另有18.10 ms的屏障等待。事件跨度含流依赖和调度，不是网络净耗时。
- 不能把上一张表的D2H极差、刷新极差、下一张表的H2D极差相加，最快与最慢卡可能交换。已有证据定位到等待发生的位置，仍需将回传和刷新分别优化后重测，才能说明可消除多少整步时间。

## 复现环境与命令

- openEuler 24.03 LTS-SP4，aarch64，<term>Ascend 950PR&950DT系列产品</term>中的950DT，驱动25.6.rc3.1，CANN Toolkit及950-ops 9.2.1，Python 3.11.6，PyTorch 2.10.0+cpu，torch_npu 2.10.0.post7，TileLang 0.1.16，NumPy 2.2.6，Transformers 5.22.2，Triton Ascend 3.6.0.post3。固定[TileKernels 370fc7f](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18)、[FSDPTurbo验证分支9b22bb4](https://gitcode.com/sparse/FSDPTurbo/tree/9b22bb4e929ba85b53a7713181630e83a61058fa)。使用项目指定的四类核，不代表整个TileKernels包已满足其推荐环境。主干的可选AscendC、PyPTO等实现未全部加载，三组使用同一套回退；Sinkhorn更新实际执行TileLang。
- [PTB数据和模型构造](SINKHORN_PTB_VALIDATION.md#复现)，训练语料SHA-256为`fcea919f6cf83f35d4d00c6cbf08040d13d4155226340912e2fef9c9c4102cbf`。种子1541，β=0.95、τ=0.001、ε=1e−20、K=11，主干AdamW学习率0.0005。旧机CPU/Gloo的24个数学用例与6个时间线窗口也在本机复跑，输出与[原记录](validation/sinkhorn_rfc_audit.json)逐字节相同。
- 本次四卡任务用0–3号卡，同一NUMA节点3、UB互联；单/双卡PTB用4或4、5号卡，节点1。每rank绑4个CPU核，具体见JSON；独立稠密对照共用节点3的16核。不同任务可以在不同卡组并行，宿主机有其他用户，未做整机独占。复现前按当地调度规则取得设备，下列为分配后执行的负载命令，不能复用本次卡号作为固定配置。

激活隔离的CANN、Python环境和编译缓存。将两个源码根目录加入PYTHONPATH，PTB_DATA指向含三个切分的目录，DS_CHECKPOINT指向含索引及第47、48分片的DeepSeek-V4.1-Flash-1017目录，OUT指向新的可写目录。使用四卡时，首次可先将扩卡脚本改为预热1次、采样2次做短测；确认五个形状通过后再正式采样。

```bash
export TILELANG_DEFAULT_TARGET=ascend OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$TILEKERNELS_ROOT:$FSDPTURBO_ROOT"
torchrun --standalone --nproc-per-node=4 validation/benchmark_sinkhorn_scaling.py --warmup 5 --repeats 30 --output "$OUT/forward.json"
torchrun --standalone --nproc-per-node=4 validation/benchmark_sinkhorn_scaling.py --warmup 5 --repeats 30 --reverse --output "$OUT/reverse.json"
torchrun --standalone --nproc-per-node=4 validation/benchmark_sinkhorn_tilelang_memory.py --native-bf16 --rows 3000320 --modes fused_prepare_writeback --warmup 5 --samples 30 --output "$OUT/dense.json"

# P分别为1、2、4，与当次分配的卡数一致。每次使用独立目录。
torchrun --standalone --nproc-per-node="$P" validation/compare_sinkhorn_placement.py \
  --steps 36 --warmup 6 --sample-device --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --output "$OUT/ptb$P"
cp "$OUT/ptb$P/results.json" "$OUT/ptb$P.json"

torchrun --standalone --nproc-per-node=2 validation/diagnose_sinkhorn_ptb.py \
  --mode writeback --steps 2 --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --output "$OUT/wb2.json"
torchrun --standalone --nproc-per-node=4 validation/diagnose_sinkhorn_ptb.py \
  --mode writeback --steps 3 --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --output "$OUT/wb4.json"
torchrun --standalone --nproc-per-node=4 validation/diagnose_sinkhorn_ptb.py \
  --mode wait --steps 36 --ptb "$PTB_DATA" --checkpoint "$DS_CHECKPOINT" --output "$OUT/wait4.json"
```

无需设备即可复核。默认使用仓内原始记录，传入目录可读取新一轮结果。检查各组完整性标志、样本数量、逐rank最大值、状态摘要及两档步长。作图另需Matplotlib和中文字体。

```bash
python3 validation/summarize_sinkhorn_rfc.py
python3 validation/summarize_sinkhorn_rfc.py "$OUT"
python3 validation/plot_sinkhorn_rfc.py "$CJK_FONT"
```
