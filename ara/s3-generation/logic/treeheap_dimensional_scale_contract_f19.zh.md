# TreeHeap 层间量纲与 parent 直接读出验证

日期：2026-09-14  
Claim：`S3-TREEHEAP-DIMENSIONAL-SCALE-CONTRACT-F19`  
状态：阶段 A、source-count 与 target-concept 冻结 smoke 已完成；得到部分支持，
READ-facing 与匹配训练尚未解决，不把实验相关性写成数学证明。

## 1. 问题

当前 E01/F18 上层 protocol tree 对两个有效 child 使用：

\[
p_N=\frac{l+r}{\sqrt 2}.
\]

该式把 parent 当作正交低通系数；但共享 UP/READ/Decoder 又把不同深度的
状态当作同一种 `H_state` 使用。对于相关系数为 \(\rho\)、等方差为
\(\sigma^2\) 的 child，有：

\[
\operatorname{Var}(p_N)=\sigma^2(1+\rho).
\]

因此它只在 \(\rho=0\) 时保持尺度；对常量输入 \(l=r=c\)，递归覆盖
\(n\) 个 leaf 后得到 \(\sqrt n c\)。F15 已说明 source 计数仍可从 root
恢复，F16--F18 又未得到稳定的跨表达族目标方向；这些结果没有回答
“层间数值坐标不相容是否妨碍同一 Decoder 直接读取 parent”。

F19 将数学合同与工程读出分开：代数性质必须先演绎成立；冻结观察和匹配
训练只判断不同合法 parent 定义对读出的影响。

## 2. 三个算子臂

所有 child 状态单位记为 \([H]\)，覆盖 leaf 数分别为 \(m_l,m_r\)。

### N：当前正交低通系数

\[
p_N=\frac{l+r}{\sqrt2}.
\]

它量纲闭合，但不保持常量值，也不保证跨深度值域一致。

### M：强度量/语义密度基线

\[
p_M=\frac{m_l l+m_r r}{m_l+m_r}.
\]

它满足：

\[
[p_M]=[H],\qquad F_M(c,c)=c,
\]

并且 parent 位于 child 的凸包内。只保留 \(p_M\) 时不可逆，符合低分辨率
像素或有损 coarse state 的定义。

### R：补全量纲后的 C13 参考归一化

从独立 calibration split 固定参考原点 \(o\) 和参考半径 \(r_H>0\)，其中
\([o]=[r_H]=[H]\)：

\[
a=\frac{l-o}{r_H},\qquad b=\frac{r-o}{r_H},
\]

\[
s=\sqrt{\lVert a\rVert^2+\lVert b\rVert^2+\epsilon},
\]

\[
u=\frac{a+b}{\sqrt2s},\qquad
d=\frac{b-a}{\sqrt2s},\qquad
p_R=o+r_Hu.
\]

这里 \(a,b,s,u,d\) 均无量纲，\(p_R\) 与 leaf 具有相同单位。完整状态
\((p_R,d,s)\) 可逆：

\[
u=\frac{p_R-o}{r_H},\quad
a=\frac{s(u-d)}{\sqrt2},\quad
b=\frac{s(u+d)}{\sqrt2},
\]

\[
l=o+r_Ha,\qquad r=o+r_Hb.
\]

R 将幅度保存在 \(s\) 中，parent 本身主要保存方向。因此它有界且完整
状态可逆，但一般不满足 \(F_R(c,c)=c\)。这正是需要与 M 分开的定义。

## 3. 阶段 A：代数合同，不使用训练结果

在 CPU/float64 上检查并保存解析式与数值复算：

1. 单位闭合：每次加减只发生在相同单位之间，归一化变量必须无量纲；
2. 零点：三个算子检查 \(F(0,0)\)；
3. 常量保持：M 必须满足 \(F_M(c,c)=c\)，N/R 明确记录不满足；
4. 凸包：M 的每个 parent 必须位于 child 凸包；
5. C13 闭合：R 的 FOLD/UNFOLD 最大误差不超过 `1e-10`（float64）；
6. C13 有界：\(\lVert u\rVert^2+\lVert d\rVert^2\leq1\)；
7. parent 不可逆边界：N/M/R 的 parent-only 映射均不得被写成无损恢复。

这些是公式准入门，不以语料或统计优劣改变。N 可以作为历史对照继续运行，
但不得再被称为“天然尺度保持”。

## 4. 阶段 B：冻结 checkpoint 的坐标观察

固定 E01 TreeHeap-106M pass2 checkpoint，抽取一次 protocol slots 后按 SHA-256
冻结；N/M/R 必须使用完全相同的 slots、mask、样本和 child 配对，不更新任何
参数。样本按 source token 长度分桶，并记录每对 child 的相关性。

每层记录：

- parent RMS、均值、最大范数和相对 leaf 的增益；
- 常量方向、差分方向和正交方向的传播增益；
- UP kernel 输入范数、`tanh` 饱和率和 `update/base` 范数比；
- READ branch-score 标准差、softmax 熵和 query-update 范数；
- N/M/R 在 root、middle、near-leaf 的分布距离。

该阶段只描述实际 checkpoint 落在哪个工作区间，不据此证明数学定律。

## 5. 阶段 C：共享 parent 读出

冻结 TreeHeap 和三个算子，不给读出器 leaf、detail 或 UNFOLD 结果。每个分辨率
只暴露该层 frontier；读出器结构、参数量、初始化、batch 顺序和优化步完全一致。

设置两个互补任务：

1. `source-presence/count`：检测输入 token 的存在和数量，验证信息是否可访问；
2. `target-concept`：扩展 F18 的多动词 target-presence 数据，按表达族完整留出，
   检测 coarse parent 是否保留可迁移的跨语言目标方向。

主比较使用一个不接收 depth id 的共享 head，强制所有层处于同一可读坐标系。
另设完全匹配的 `depth-conditioned` 诊断 head；若只有加入 depth id 才恢复，说明
主要问题是层间标定，而不是信息完全消失。

主要指标为 held-out AUROC、Brier score、BCE、层间 calibration drift，以及
root 相对 leaf 的差值。乱序标签、wrong-source 和 parent-shuffle 是负对照。

## 6. 阶段 D：匹配 parent-only seq2seq

只有代码 smoke、数据合同和阶段 A 完成后才提交 GPU 队列。三臂从同一个 C12
source checkpoint 新建 protocol path，不能从已经适配 N 的 E01 continuation
直接比较。每臂使用相同随机初始化、训练数据顺序、参数预算、优化器和固定步数。

Decoder 只接收选定 frontier，不读取更细层、detail 或重建 leaf。训练按 leaf、
middle、root 等概率暴露；同一个 Decoder 不接收算子名称。完整翻译质量作为
相同带宽下的 rate-distortion 观察，不要求 root 无损恢复原句。

先执行每臂 `1,000` steps 的工程 smoke；合同通过后，正式使用三个 seed、每臂
`10,000` steps。质量曲线即使暂时非单调也不提前停止；仅在 OOM、CUDA/Xid、
NaN/Inf、checkpoint/reload/evidence 损坏或 step 不前进时终止。

## 7. 预注册判读

- O0：三臂 slots、mask、数据、初始化与 step 合同一致；
- O1：阶段 A 全部对应恒等式通过，且不存在跨单位加法；
- O2：所有训练值有限，checkpoint 可精确 reload；
- P1：M 或 R 的跨深度 parent RMS 变异明显小于 N；
- P2：M 或 R 的 UP/READ 饱和率降低，且 bounded update 的相对作用量不随深度
  系统性消失；
- P3：无 depth id 的共享 head 在 root 上相对 N 至少改善 `0.03` AUROC，或将
  Brier/BCE 改善至少 `5%`；
- P4：改进在完整留出表达族上成立，并对 wrong-source/parent-shuffle 敏感；
- P5：匹配 seq2seq 中至少两个 seed 改善 root/middle rate-distortion，且没有靠
  leaf/detail bypass 完成。

判读：

- M 胜出：`H_state` 更符合强度量/语义密度定义，默认 FOLD 应以加权均值为基座；
- R 的完整状态稳定但 parent-only 失败：C13 适合作为 codec，不适合作为直接
  coarse state；
- `depth-conditioned` 显著优于共享 head：优先增加显式尺度坐标或规范化；
- 数值工作区改善但读出不改善：尺度不相容不是当前语义失败的充分原因；
- 三臂都失败且 source task 成功、target task 失败：问题仍在跨语言语义协议，
  不能归因于 FOLD 擦除。

## 8. 结论边界

F19 不以 GPU 结果证明量纲自洽；量纲自洽由阶段 A 的定义与恒等式决定。实验只
判断不同自洽表示合同是否改变当前架构的可读性和训练效率。单次 smoke 不授权
替换生产 FOLD，也不把低分辨率 parent 描述为可以无损恢复完整句子。

## 9. Stage A/source-count smoke 结果（io task 442）

任务 440 暴露了错误的 slots 比较合同，任务 441 修复为同一 protocol depth 内比较；
随后任务 442 又把汇总位置显式修正为 `level == 0`，保留前两次 evidence，不覆盖。
任务 442 使用 256 个 F15 source-count 样本、E01 TreeHeap-106M checkpoint，全程冻结模型：

- 三臂同深度 slots 的 SHA-256 一致，全部数值有限，checkpoint 状态未变化；
- M 常量保持误差为 `0`；R 的 FOLD/UNFOLD float64 最大误差为
  `8.88e-16`，坐标能量为 `0.9999999999993`；
- depth `5/6/7` 的 root RMS：N 为 `0.866/1.207/1.695`，M 为
  `0.612/0.604/0.599`，R 为 `0.503/0.536/0.510`；
- 同一无 depth-id 线性读出器的 root source-count R2：N 为
  `0.9966/0.9915/0.9682`，M 为 `0.9988/0.9998/0.9999`，R 为
  `0.9975/0.9985/0.9976`；三深度宏平均分别为 `0.98545/0.99951/0.99787`；
- 每层单独拟合时三臂 R2 都接近 `0.999`。因此信息并未在 N 中直接消失，主要差异符合
  跨深度坐标标定失配；
- 预注册的 `>=0.03 R2` 主增益门未通过：M 相对 N 只提高 `0.01406`；
  但共享/局部读出差距缩小门通过。

这支持“当前 N 算子存在可测的深度尺度漂移”，但 source-count 是合成任务，不足以证明它是
跨语言语义失败的充分原因，也不授权生产替换。

## 10. Target-concept 冻结读出执行补充（task 提交前）

下一 smoke 固定使用 F18 已归档 manifest `5a0a453b...57e757b3c` 的 1680 行、
5 个概念和 21 个表达族。模型仍固定为同一个 E01 checkpoint，不训练 TreeHeap：

1. 每个概念逐个完整留出一个表达族；训练只用其余族的 `train` 行，测试只用留出族的
   `eval` 行；
2. 对每个算子分别拟合一个不接收 depth id 的共享对角 LDA 线性方向，训练时同时暴露
   depth `5/6/7` 的 root/leaf；概率由训练集上的共享一维 logistic 标定器给出；
3. depth-conditioned 诊断只允许为同一方向重拟合一维温度与截距，不改变方向；
4. 保存 AUROC、BCE、Brier、乱序训练标签与 parent-shuffle 对照；
5. P3 仍按原门判断：M/R 相对 N 的 root AUROC 至少 `+0.03`，或 BCE 至少改善 `5%`。

由于正比例缩放不改变单一深度内排序，AUROC 对纯尺度漂移天然不敏感；因此 BCE/Brier 和
共享标定器相对 depth-conditioned 标定器的差距，是这一步不可省略的主要观察量。

## 11. Target-concept 冻结读出结果（io task 443）

任务 443 使用固定 E01 checkpoint 与 F18 manifest，运行 `117.32` 秒。三臂同深度 slots 哈希
完全一致，模型冻结、有限值和表达族留出合同均通过。

### 11.1 FOLD parent

跨 21 个完整留出表达族、depth `5/6/7` 的共享 root 宏平均结果：

| operator | AUROC | BCE | Brier |
| --- | ---: | ---: | ---: |
| N native L2 | 0.5742 | 0.7764 | 0.2758 |
| M support mean | 0.6233 | 0.7899 | 0.2750 |
| R reference radius | 0.6136 | 0.8049 | 0.2809 |

M 相对 N 的 AUROC 增益为 `+0.0491`，越过预注册的 `+0.03` 门；R 也增加
`+0.0394`。M 在 21 个表达族中 `15` 个提高、`5` 个降低、`1` 个持平，五个概念的
平均增量均为正。M 的 shuffled-train 与 parent-shuffle AUROC 分别为 `0.5193/0.4876`，
低于真实 parent 的 `0.6233`，说明排序信号依赖输入与正确标签关系。

但概率指标没有同步成立：M 的 BCE 相对 N 恶化 `1.74%`，所有 FOLD 臂的 Brier 都高于
平衡常数预测器的 `0.25`。因此当前结果支持“留出族的线性排序方向更容易从 M/R parent
读出”，不支持“已经得到校准良好的目标概率”。

### 11.2 READ-facing state

经过 checkpoint 中按 N 训练的 UP kernel 后，root AUROC 为：

| operator | AUROC | BCE |
| --- | ---: | ---: |
| N native L2 | 0.5709 | 0.7604 |
| M support mean | 0.5680 | 0.7521 |
| R reference radius | 0.5672 | 0.7640 |

FOLD parent 上的排序优势在 READ-facing state 中消失。冻结替换把 M/R 状态送入为 N 坐标训练的
UP/READ 参数，不能据此区分“算子收益不可训练”与“现有私有协议不兼容”。这正是匹配训练不能
省略的原因。

### 11.3 当前判读

- 代数上：M 是量纲闭合、常量保持的 intensive state；R 的完整状态闭合可逆；
- source-count 上：N 没有擦除计数信息，但造成跨深度标定漂移；
- target-concept 上：M/R 的原始 FOLD parent 留族排序优于 N，P3/P4 的冻结读出部分通过；
- 概率与 READ-facing 上：没有形成一致胜利，不能替换产品 FOLD；
- 因果边界：M 同时改变尺度合同和不等长子树的 support weighting，当前结果尚未把两种作用分离。

下一步进入 Stage D 前先增加一个 `pair_mean=(l+r)/2` 诊断臂，区分“常量保持/尺度归一化”与
“按覆盖 leaf 数重新加权”；随后从同一个 pre-protocol checkpoint 对 N/M 做匹配短训练，使各自
UP/READ 学习自己的坐标协议。固定质量指标只观察，不设置趋势停止门。
