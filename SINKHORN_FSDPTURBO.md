# FSDPTurbo 同事版的 SinkhornMomentum 与论文有什么区别

同事分支实现了 DeepSeek 论文的四步更新，并把它拆成可以在多张昇腾卡上按行分片执行的算子。**给它相同的梯度、历史动量、逻辑表和论文超参数，数学目标与论文 Algorithm 1 一致。直接使用分支默认值，则从第一步起就可能算出不同的新权重。** 以下对照同事代码提交 `88f08ed` 和与它对应的验证报告。[整表参考实现](https://gitcode.com/sparse/FSDPTurbo/blob/88f08ed420807728a416ca244fc574ed3fc3960b/fsdp_turbo/ops/engram_sinkhorn/reference.py) · [论文 Algorithm 1](https://arxiv.org/html/2609.19969v1#S2.SS5)

| 项目 | DeepSeek 论文预训练 | moth-112m 默认 | FSDPTurbo 同事版默认 |
| --- | --- | --- | --- |
| 动量系数 $\beta$ | 0.95 | 0.95 | **0.9** |
| 屏蔽阈值系数 $\tau$ | 0.001 | 0.1 | **0.01** |
| 求平均行长度的分母 | 全表行数 | 候选长度非零的行数 | **全表逻辑行数，含零行，排除物理填充** |
| 归一化次数 $K$ | 11 | 5 | **5** |
| 范数之后加的 $\varepsilon$ | $10^{-20}$ | $10^{-8}$ | **$10^{-8}$** |
| 更新幅度修正 $\gamma$ | 0.18 | 0.18 | **0.18** |
| 传给算子的学习率 | Engram 组取基础学习率的 5 倍 | 参数组直接使用传入的 `lr` | `recipe.lr` 默认 0.001，直接使用传入值 |

数值取自各自的预训练配置或构造函数。测试脚本还会覆盖这些值来验证边界行为。[论文预训练配置](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2) · [moth-112m 公式对照](SINKHORN_MOTH_112M.md) · [同事版默认配置](https://gitcode.com/sparse/FSDPTurbo/blob/88f08ed420807728a416ca244fc574ed3fc3960b/fsdp_turbo/ops/engram_sinkhorn/recipe.py#L21)

## 第一步　同一动量公式，当前梯度的权重不同

以 $G_t$ 表示本步梯度、$M_{t-1}$ 表示旧动量。同事代码中的 `direction` 或 `q` 对应我们一直使用的候选方向 $A$。

$$
\begin{aligned}
M_t &= \beta M_{t-1}+(1-\beta)G_t,\\
A   &= \beta M_t+(1-\beta)G_t
     = \beta^2 M_{t-1}+(1-\beta^2)G_t.
\end{aligned}
$$

代入 $\beta=0.9$，同事版保存的动量给当前梯度 **10%** 的权重，本步候选方向给它 **19%**。论文的两个比例分别为 **5%** 和 **9.75%**。例如一个表元素的旧动量为 0、本步梯度为 1，同事默认给出 $M_t=0.1,\ A=0.19$，论文给出 $M_t=0.05,\ A=0.0975$。后面还要筛选和平衡，因此不能直接用这两个候选值的比值预测最终步长。[参考实现第 81–86 行](https://gitcode.com/sparse/FSDPTurbo/blob/88f08ed420807728a416ca244fc574ed3fc3960b/fsdp_turbo/ops/engram_sinkhorn/reference.py#L81)

## 第二步　真实的零行计入分母，填充行排除

设一张逻辑 Engram 表有 $m$ 个可查表项。即使其中某一行本步候选方向全零，它也占这 $m$ 行中的一行。为在硬件上对齐而额外分配的尾部行则排除在 $m$ 之外。同事版在更新前求一次全表阈值，此后各轮共用这份掩码。

$$
\rho_i=\lVert A_{i,:}\rVert_2,\qquad
T=\tau\,\frac{\sum_{i=1}^{m}\rho_i}{m},\qquad
U^{(0)}_{i,:}=A_{i,:}\,\mathbf{1}[\rho_i>T].
$$

**用同一组候选长度看三个默认版本会保留哪些行。** 假设四条真实表项的候选长度依次为 $(1,\ 0.01,\ 0.001,\ 0)$。固定这组数，可以单独考察第二步。即使硬件另分配了两行作为填充，同事版也按 4 行算平均。

| 版本 | 平均行长度 | 阈值 | 过筛行号（从 1 编号） |
| --- | ---: | ---: | --- |
| 论文 | 1.011 ÷ 4 = 0.25275 | 0.00025275 | 1、2、3 |
| 同事版 | 1.011 ÷ 4 = 0.25275 | 0.0025275 | 1、2 |
| moth-112m | 1.011 ÷ 3 = 0.337 | 0.0337 | 1 |

多卡分片时，各卡先加总本地的行长度和逻辑行数，再在同一张表的分片组内分别求和、相除。这样行数少的分片也能得到正确的权重。等于阈值的行屏蔽本步权重更新，有效行的动量仍按第一步写回。接口接收归并、同步和裁剪后的稠密梯度，未命中行填零，历史动量仍可使其候选方向非零。[分片执行器第 97–119 行](https://gitcode.com/sparse/FSDPTurbo/blob/88f08ed420807728a416ca244fc574ed3fc3960b/fsdp_turbo/ops/engram_sinkhorn/step.py#L97) · [分支接口说明](https://gitcode.com/sparse/FSDPTurbo/blob/88f08ed420807728a416ca244fc574ed3fc3960b/docs/zh/features/engram_sinkhorn.md)

## 第三步　行列交替的数学相同，多卡要合并列统计

同事版和 moth-112m 默认做“行、列、行、列、行”，论文预训练做 11 次。每次归一化都将当前向量除以它的 L2 长度加 $\varepsilon$。设 $V$ 是一轮行归一化后的矩阵，$I_r$ 是第 $r$ 张卡持有的行集合，那么第 $j$ 列的下一轮缩放系数为

$$
c_j=\frac{1}{\sqrt{\sum_r\sum_{i\in I_r}V_{ij}^2}+\varepsilon}.
$$

例如某列在两张卡上各有一个非零值 3 和 4。两卡合并平方和后，用同一个分母 $5+\varepsilon$，结果约为 0.6 和 0.8。同事版可以把这个倒数留到下一次按行计算时再乘，最后一次行归一化也可以和权重写回合并。对默认的五轮，这样仍完整执行了三次按行、两次按列，分块、缓存和跨卡求和只是这五轮的执行方式。跨卡求和需要调用方传入同一逻辑表的分片组。[分片执行器第 120–136 行](https://gitcode.com/sparse/FSDPTurbo/blob/88f08ed420807728a416ca244fc574ed3fc3960b/fsdp_turbo/ops/engram_sinkhorn/step.py#L120)

## 第四步　传入组学习率，最后写回时舍入

同事版把学习率、幅度修正和列数的平方根合成一个标量。下面用 $\operatorname{cast}_W$ 表示转换到权重存储精度。若权重存为 BF16，计算顺序是先将旧权重读成 FP32，在 FP32 中完成减法，最后把**新权重**转回 BF16。

$$
s=\eta_{\mathrm{group}}\gamma\sqrt n,\qquad
W_{t+1}=\operatorname{cast}_W\!\left(\operatorname{FP32}(W_t)-s\,U^{(K)}\right).
$$

moth-112m 在乘有效学习率之前就把**更新方向**转成权重精度。同一组输入和超参数下，两种舍入位置也可能产生不同的 BF16 权重。论文伪代码给出的是数学减法。实际分块归约或融合乘加还可能带来细小的 FP32 差异。[整表参考实现第 91–99 行](https://gitcode.com/sparse/FSDPTurbo/blob/88f08ed420807728a416ca244fc574ed3fc3960b/fsdp_turbo/ops/engram_sinkhorn/reference.py#L91) · [moth-112m 写回](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L96)

### 精度对照：哪些数以 FP32 计算，哪个数先转成 BF16

| 计算阶段 | 精度是否相同 | 具体做法 |
| --- | --- | --- |
| 读取梯度 | **相同** | 两边都用 FP32 梯度开始计算。输入是 BF16 时，先转为 FP32。 |
| 更新和保存动量 | **相同** | 两边都用 FP32 计算动量，再把结果按 FP32 保存，供下一训练步使用。 |
| 计算候选方向、行长度、平均值和行列归一化 | **相同** | 两边都用 FP32 完成这些计算。第二步平均值的分母选取有区别，属于算法差异。 |
| 更新 BF16 权重 | **不同** | **社区版**先把更新方向转成 BF16，再更新权重。**同事版**用 FP32 做完权重减法，再把新权重转成 BF16。 |

**“跨步保存”就是这一步算完，留给下一步用。** 例如第 10 步算出的动量 $M_{10}$，到了第 11 步就是公式里的“上一步动量”。社区代码把存放这张动量矩阵的变量叫 `buf`，同事代码叫 `momentum`。两边保存的都是 FP32 动量。

读取一个已经存成 BF16 的数再转成 FP32，只是让接下来的计算拥有更高精度；以前写入 BF16 时丢掉的数字无法恢复。两种实现都可以把权重本身存成 FP32；此时提前转成权重精度这一步不会损失方向的精度。[社区动量及写回](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L78) · [同事版输入约定](https://gitcode.com/sparse/FSDPTurbo/blob/88f08ed420807728a416ca244fc574ed3fc3960b/fsdp_turbo/ops/engram_sinkhorn/reference.py#L36) · [Triton 权重写回](https://gitcode.com/sparse/FSDPTurbo/blob/88f08ed420807728a416ca244fc574ed3fc3960b/fsdp_turbo/ops/engram_sinkhorn/engram_sinkhorn_triton.py#L119)

**只看一个权重元素。** 为了单独看舍入，假设两边前面算出的方向相同。取旧权重 $w=0.5$，有效学习率 $\gamma\eta=0.5$，已经乘过 $\sqrt n$ 的方向分量为 $d=1+1/512$。这些数只用于演算。在 1 的上方，相邻的两个 BF16 数是 $1$ 和 $1+1/128$，因此把 $d$ 存为 BF16 会得到 1。

$$
\begin{aligned}
w_{\mathrm{moth}} &= 0.5-0.5\times 1 = 0,\\
w_{\mathrm{FSDPTurbo}} &= 0.5-0.5\times(1+1/512) = -1/1024.
\end{aligned}
$$

最后的 $-1/1024$ 本身能被 BF16 精确表示，所以同事版写回后仍保留这个小差值。这个例子中，两个结果都存进 BF16，差别来自**在减法之前舍入方向，还是在减法之后舍入新权重**。

**同事的算子内部没有自动乘 5。** 若基础学习率是 0.001，要复现论文的 Engram 参数组设置，应传入 `lr=0.005`。乘到已经包含 $\sqrt n$ 的更新方向上的系数便是 $0.18\times0.005=0.0009$。如果直接用分支默认的 `lr=0.001`，这个系数是 0.00018。完整复现论文预训练的数学配方，还应显式传入 $\beta=0.95,\ \tau=0.001,\ K=11,\ \varepsilon=10^{-20},\ \gamma=0.18$。[分支配方](https://gitcode.com/sparse/FSDPTurbo/blob/88f08ed420807728a416ca244fc574ed3fc3960b/fsdp_turbo/ops/engram_sinkhorn/recipe.py) · [论文预训练设置](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)

## 验证报告验证的是哪套公式

12 月 2 日的 v3 报告对应本文检查的同一个代码提交。报告记录 48 项单测通过，并在 2 卡和 4 卡上把分片后的权重、动量、掩码与完整 CPU 表的参考结果对照，覆盖不均匀分片、空分片和全空表。另列出的 14 个数值用例全部通过，其中一项 FP32 权重最大绝对差为 $5.96\times10^{-8}$。这组数值用例采用专门的测试参数，例如 $\beta=0.75,\ \tau=0.4,\ \varepsilon=0.025,\ \eta=0.2,\ \gamma=0.5$；它检验分块实现与参考公式在相同配方下的结果。报告把真实训练入口集成列为待验证项，该提交仍使用原有的训练优化器。以上为同事报告的数据，本次只核对源码和报告。[v3 验证报告](https://gitcode.com/sparse/FSDPTurbo/blob/34ed8e9ca0627379379972999109a102348fbd70/reports/sinkhorn-momentum.md)
