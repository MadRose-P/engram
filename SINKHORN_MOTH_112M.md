# SinkhornMomentum 的四步公式：DeepSeek 论文与 moth-112m 实现对照

假设现在要更新一张 Engram 表。我们已经有当前权重 $W_t$、本步梯度 $G_t$ 和上一步保存的动量 $M_{t-1}$。它们都是 $m \times n$ 的矩阵，每一行是一条记忆向量，每一列是向量的一个坐标。目标是得到供下次前向查表的 $W_{t+1}$，并保存下一步优化要用的 $M_t$。下面沿用论文的符号，把社区实现 `SinkhornMomentum.step()` 的每一步写成公式。[论文 Algorithm 1](https://arxiv.org/html/2609.19969v1#S2.SS5) · [moth-112m 源码，固定版本](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L64)

## 第一步　保存动量，算出本步候选方向

论文和社区实现使用相同的两式。先把旧动量和当前梯度加权平均，再用刚算出的动量求本步候选方向 $A$。

$$
\begin{aligned}
M_t &= \beta M_{t-1} + (1-\beta)G_t,\\
A   &= \beta M_t + (1-\beta)G_t\\
    &= \beta^2 M_{t-1} + (1-\beta^2)G_t.
\end{aligned}
$$

在社区代码里，`buf` 是跨步保存的 FP32 动量，首次使用时初始化为零。`grad` 是转为 FP32 的梯度。第 83 行把新动量写回 `buf`，第 84 行把候选方向存到临时变量 `U`。取 $\beta=0.95$，长期保存的动量给当前梯度 5% 的权重；本步的候选方向给它 9.75%。后面改动 `U` 时，`buf` 仍保留第一式算出的结果。[源码第 78–84 行](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L78)

**这里平方的是 $\beta$。** Adam 会额外为每个参数保存梯度平方的滑动平均。比如同一坐标连续收到正负交替的梯度，带符号的平均值可以很小，平方的平均值仍可很大。SinkhornMomentum 只保存带符号的梯度动量，接下来用本步矩阵的行、列长度调节幅度。[论文第 2.5 节](https://arxiv.org/html/2609.19969v1#S2.SS5)

## 第二步　屏蔽极小行，两个版本在这里开始分歧

两边先求 $A$ 中每一行的 L2 长度。设 $S$ 为候选方向长度大于零的行号集合。

$$
\rho_i=\sqrt{\sum_{j=1}^{n} A_{ij}^2},\qquad
S=\{i \mid \rho_i>0\}.
$$

**论文把全部 $m$ 行计入平均，社区实现只数 $S$ 中的行。** 零行对分子的贡献本来就是零，真正改变结果的是分母。若全表行长度都为零，社区实现把均值设为零。

$$
\bar{\rho}_{\mathrm{paper}}=\frac{\sum_{i=1}^{m}\rho_i}{m},
\qquad
\bar{\rho}_{\mathrm{moth}}=
\begin{cases}
\displaystyle\frac{\sum_{i\in S}\rho_i}{\lvert S\rvert}, & \lvert S\rvert>0,\\[6pt]
0, & \lvert S\rvert=0.
\end{cases}
$$

将各自的均值代入同一条筛选公式。论文预训练使用 $\tau=0.001$，社区的构造函数默认使用 $\tau=0.1$。

$$
U^{(0)}_{i,:}=
\begin{cases}
A_{i,:}, & \rho_i>\tau\bar{\rho},\\
0,       & \rho_i\leq\tau\bar{\rho}.
\end{cases}
$$

**用四行看出差别。** 假设候选方向的行长度依次为 $(1,\ 0.0004,\ 0,\ 0)$。先让两边都取 $\tau=0.001$，单独看分母的影响。

| 平均方式 | 平均行长度 | 屏蔽阈值 | 第 2 行的本步更新 |
| --- | ---: | ---: | --- |
| 论文，除以 4 | 0.2501 | 0.0002501 | 0.0004 高于阈值，保留 |
| 社区，除以 2 | 0.5002 | 0.0005002 | 0.0004 低于阈值，置零 |

社区作者在注释里解释，大哈希表可能有许多零行。把它们计入分母会拉低阈值，使一些已衰减得很弱的历史动量仍能通过筛选。这里看的是含动量的 $A$。即使某行本步梯度为零，只要候选方向仍有长度，它也会被社区实现计入 $S$。一行被屏蔽时，这一步将它的候选更新置零，它原来的权重仍可供前向查表。[源码第 85–90 行](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L85)

## 第三步　交替平衡行、列，社区默认做 5 轮

从筛选后的 $U^{(0)}$ 出发，每一轮都读取上一轮的结果。奇数轮按行，同一条记忆的所有坐标共用一个除数。偶数轮按列，同一个特征在所有记忆上的坐标共用一个除数。

$$
\begin{aligned}
U^{(k)}_{i,:}
&=\frac{U^{(k-1)}_{i,:}}{\lVert U^{(k-1)}_{i,:}\rVert_2+\varepsilon}
&& (k=1,3,5,\ldots),\\[8pt]
U^{(k)}_{:,j}
&=\frac{U^{(k-1)}_{:,j}}{\lVert U^{(k-1)}_{:,j}\rVert_2+\varepsilon}
&& (k=2,4,6,\ldots).
\end{aligned}
$$

| 设置 | 论文预训练 | moth-112m 默认 |
| --- | --- | --- |
| 轮数 $K$ | 11 次，5 轮行→列，再按行 1 次 | 5 次，2 轮行→列，再按行 1 次 |
| 分母稳定项 $\varepsilon$ | $10^{-20}$ | $10^{-8}$ |

例如对一张 $4\times2$ 的表，代码的 `norm(dim=1, keepdim=True)` 沿两列求长度，得到四个除数，每行一个；`dim=0` 则得到两个除数，每列一个。回到第二步的四行例子，第 2 行在社区实现里被清零，因此它对后续每列平方和的贡献都是零。这样，屏蔽一行也可能改变其他保留行的更新结果。[源码第 91–95 行](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L91)

## 第四步　乘以列数的平方根，算出改变量并写回

两边都将最后一轮的矩阵乘以 $\sqrt n$。末轮按行归一化后，保留行的 L2 长度约为 1，行内各坐标的均方根（RMS）约为 $1/\sqrt n$。乘完后，这一行的 RMS 约为 1。例如某行是 $(0.6,0.8,0,0)$，有四列，乘以 2 得 $(1.2,1.6,0,0)$。四个数的平方和为 4，除以 4 再开根号，RMS 正好是 1。

$$
\Delta_t=\sqrt n\,U^{(K)}.
$$

设 $\eta_{\mathrm{group}}$ 是本步传给 Engram 参数组的学习率。论文的数学更新为

$$
D_t=\gamma\,\eta_{\mathrm{group}}\,\Delta_t,\qquad
W_{t+1}=W_t-D_t,\qquad \gamma=0.18.
$$

社区代码在写回前还指定了精度转换。用 $\operatorname{cast}_{W}$ 表示转换到权重的存储精度，第 97 行可写成

$$
W_{t+1}
=W_t-0.18\,\eta_{\mathrm{group}}\,
  \operatorname{cast}_{W}(\Delta_t).
$$

例如权重用 BF16 保存，这份代码先把 FP32 方向转为 BF16，再乘有效学习率、更新权重。`p.add_` 会直接改写权重表。$W_t$ 和 $W_{t+1}$ 分别表示这块存储在本步更新前、更新后的值。[源码第 96–97 行](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L96)

**5 倍出现在哪里？** 论文预训练先把 Engram 参数组的学习率设成基础学习率的 5 倍，随后用 0.18 修正 Sinkhorn 更新幅度，使其接近 Adam。社区文件的 `build_optimizers()` 把普通 token embedding、预测头和各层 Engram 表放进同一组，统一使用调用者传入的 `lr`。

$$
\begin{aligned}
\eta_{\mathrm{group}}^{\mathrm{paper}} &= 5\,\eta_{\mathrm{base}},\\
\eta_{\mathrm{group}}^{\mathrm{moth}}  &= \eta_{\mathrm{passed}}.
\end{aligned}
$$

对本项目的 Engram 算子，如果训练器传入的已经是该组学习率，写回时的系数就是 $0.18\,\eta_{\mathrm{group}}$。将来用这份社区代码对拍时，先确认第二步用哪种均值，再对齐轮数、稳定项、学习率和权重精度，才能逐行比较写回的数值。[社区源码第 100–115 行](https://huggingface.co/darioooooo0o/moth-112m/blob/dc6641cfe6ee0fac393f8ab90ddf20c912dd2cf2/code/tiny_agent/optim.py#L100) · [论文预训练配置](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)
