# TreeHeap 预测熵退火验证

日期：2026-09-14  
Claim：`S3-TREEHEAP-PREDICTIVE-ENTROPY-ANNEALING-F20`  
状态：精确 oracle 支持；当前冻结 protocol 的有效退火假设不支持，观察到错误自信坍缩。

## 1. 假设

词本身不是熵。给定固定预测目标 (Y) 和当前上下文 (C)，词或子结构是一次观察，
它通过更新后验分布而提供信息：

\[
I(Y;X\mid C)=H(Y\mid C)-H(Y\mid C,X).
\]

因此这里所说的 TreeHeap “退火”不是 hidden state 的数值变小，而是同一个目标分布
在合并更多有效证据后，平均不确定性降低，并且更接近真值。只降低预测熵但提高真值
NLL，属于错误的自信坍缩，不算退火成功。

## 2. 数学边界

若左右观察在给定 (Y) 后条件独立，则：

\[
P(Y\mid L,R)\propto \frac{P(Y\mid L)P(Y\mid R)}{P_0(Y)}.
\]

若 node 保存相对先验的对数证据

\[
\eta_X(Y)=\log P(X\mid Y),
\]

则精确合并为：

\[
\eta_P=\eta_L+\eta_R.
\]

对学习压缩 (P=F(L,R))，数据处理不等式给出：

\[
I(Y;P)\le I(Y;L,R),
\]

等价地：

\[
H(Y\mid P)\ge H(Y\mid L,R).
\]

所以 parent 不可能凭空创造关于 (Y) 的信息。合理目标不是“root 比完整 children 更有
信息”，而是让预测信息损失

\[
\Delta_{\mathrm{pred}}=H(Y\mid P)-H(Y\mid L,R)
\]

尽量接近零，同时让更大子树相对单个 leaf 提供更多关于同一 (Y) 的有效证据。

## 3. 阶段 A：精确贝叶斯 oracle

构造八分类潜变量 (Y)，每个 leaf 是给定 (Y) 后独立生成的离散观察。生成分布、
先验和精确后验均已知。对 `1/2/4/8/16` 个观察比较三种递归合并：

1. `bayes_add`：对数证据相加；
2. `native_l2`：当前 TreeHeap 形式 ((l+r)/\sqrt2)；
3. `pair_mean`：((l+r)/2)。

记录真值 NLL、预测熵、Brier、准确率、相对精确后验 KL 和最大概率误差。

预注册门：

- O0：`bayes_add` 与直接计算的精确后验最大误差不超过 `1e-12`；
- P0：`bayes_add` 的平均真值 NLL 随证据数不增加；
- P1：`bayes_add` 的平均预测熵随证据数不增加。

这一步验证测量方法和条件独立假设下的合并定律，不证明自然语言满足条件独立，也不
证明当前 hidden state 已经是对数证据坐标。

## 4. 阶段 B：冻结真实 checkpoint

固定 E01 TreeHeap-106M checkpoint 和 F18 的 1680 行、5 个目标概念、21 个完整表达族
留出清单。目标 (Y) 始终是英语目标词是否出现。TreeHeap、READ 和 Decoder 全部冻结。

对 protocol depth `5/6/7` 的每一层抽取：

- 原始 FOLD frontier；
- 经过现有 UP kernel 的 READ-facing frontier。

每个 stage 只拟合一个不接收 depth/level id 的共享对角 LDA 方向与共享概率标定器。这个
同一读出器同时读取所有 leaf、parent 和 root，避免各层分别训练后把坐标差异藏起来。
每个概念完整留出一个表达族，只在其他表达族的 train split 上拟合。

每层记录 AUROC、BCE、Brier、预测熵、置信度、乱序训练标签和 parent-shuffle 对照。
主要比较既包括 leaf/root 端点，也包括从 leaf 向 root 的每个相邻递归步。

预注册门：

- O1：全部数值有限且 checkpoint 参数逐位不变；
- O2：乱序标签的宏平均 AUROC 与 `0.5` 相差不超过 `0.08`；
- P2：FOLD root 的 BCE 至少比 leaf 低 `2%`，预测熵至少低 `0.005` nat，AUROC 不降低
  超过 `0.01`；
- P3：READ-facing root 满足相同条件；
- P4：FOLD 中至少 `60%` 的相邻向上步骤同时呈现 BCE 与预测熵不增加。

P2/P3 要求“更确定”与“更正确”同时成立。若熵下降而 BCE 上升，则明确判为错误坍缩。

## 5. 当前架构的解释边界

当前真实路径是：

```text
token id -> embedding -> Butterfly -> lifting source tree
         -> learned slot-query compressor -> protocol slots
         -> FOLD -> UP/READ -> Decoder
```

protocol leaf 是学习得到、可能互相重叠且已经观察过整棵 source tree 的 slot，并不等于
一个词或一个互斥 span。当前 `support` 也只计 slot mask，不是原始 token 的严格覆盖测度。
因此阶段 B 能判断“现有协议是否表现出预测退火”，但若失败，不能据此否定贝叶斯合并
原理，也不能把失败直接归因于单个词在向上传播时丢失。

## 6. 后续决策

- A 通过、B 通过：再做固定步数匹配训练，加入共享逐层预测头，验证退火能否改善生成；
- A 通过、B 失败：优先检查 slot ownership、重叠测度与 hidden state 是否采用可加的证据坐标；
- B 只有熵下降：记录为过度自信坍缩，不奖励该方向；
- B 的 FOLD 通过但 READ-facing 失败：问题定位到 FOLD 后的 UP/READ 坐标协议；
- A 失败：先修复 oracle 或测量脚本，禁止解释真实 checkpoint。

在阶段 A/B 完成前不启动长训练，也不替换生产 FOLD。

## 7. Smoke 结果（io task 444）

执行脚本：`../src/s3_treeheap_predictive_entropy_annealing_f20.py`  
证据：`../evidence/s3_treeheap_predictive_entropy_annealing_f20/smoke_seed13101/`  
远端运行时间：`41.39` 秒；oracle `50,000` 个样本；checkpoint 观察 `1,680` 行、
`5` 个概念、`21` 个完整表达族留出组。全部 JSON 可解析，CSV 分别包含 `15/756/36`
条 oracle、表达族逐层和逐层宏平均记录；checkpoint 哈希与 F19 相同，冻结检查通过。

### 7.1 精确贝叶斯臂

| 证据数 | Bayes NLL | Bayes 预测熵 | 准确率 |
| ---: | ---: | ---: | ---: |
| 1 | 1.40356 | 1.40351 | 0.61998 |
| 2 | 0.97279 | 0.97137 | 0.62148 |
| 4 | 0.45887 | 0.45930 | 0.84192 |
| 8 | 0.10165 | 0.10252 | 0.96354 |
| 16 | 0.00494 | 0.00494 | 0.99828 |

`bayes_add` 与直接后验的最大概率误差不超过浮点误差，O0/P0/P1 全部通过。
这支持条件独立 oracle 中“增加有效证据会在期望上同时降低真值 NLL 与预测熵”。

相同 leaf 证据若递归使用 `native_l2`，16 个观察时 NLL 为 `0.07556`、预测熵
为 `0.30702`；若使用 `pair_mean`，NLL 为 `1.03555`、预测熵为 `1.87552`。
两者都保留了大量被缩放掉的证据温度，说明普通 hidden 向量的均值或 L2 归一和不能
自动解释为贝叶斯证据相加。

### 7.2 当前冻结 TreeHeap

使用同一个跨 depth/level 读出器得到：

| stage | endpoint | AUROC | BCE | Brier | 预测熵 | 置信度 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FOLD | leaf | 0.58160 | 0.71969 | 0.26099 | 0.65021 | 0.22411 |
| FOLD | root | 0.57192 | 0.83479 | 0.28868 | 0.55012 | 0.42129 |
| READ-facing | leaf | 0.58482 | 0.70356 | 0.25475 | 0.67477 | 0.16591 |
| READ-facing | root | 0.56448 | 0.74939 | 0.26727 | 0.62332 | 0.29437 |

FOLD 从 leaf 到 root 时，预测熵下降 `0.10009` nat、置信度约增加一倍，但 BCE
恶化 `0.11510`，Brier 也恶化，AUROC 下降 `0.00967`。READ-facing 方向相同：熵
下降 `0.05145`，BCE 恶化 `0.04583`，AUROC 下降 `0.02034`。

逐相邻层观察中，FOLD 有 `89.21%` 的步骤让熵不增加，但只有 `45.08%` 让 BCE
不增加；READ-facing 分别为 `73.33%/42.86%`。O1/O2 通过，P2/P3/P4 全部失败。

### 7.3 判读

1. 贝叶斯证据退火作为明确概率模型中的原理成立；
2. 当前 TreeHeap protocol 向上递归确实让共享读出概率更尖锐，但没有让目标预测更正确；
3. 因此当前现象应称为“置信度/温度放大”或“错误自信坍缩”，不能称为有效语义退火；
4. F19 的 root BCE 恶化在逐层观察中得到复现，不是只比较两个端点造成的假象；
5. 结果没有证明 `native_l2` 是唯一原因。slot overlap、非证据坐标、FOLD 与 READ 私有
   协议不匹配都仍是候选机制。

下一步不应直接奖励低熵，而应先补充 token/span ownership 测度，并训练一个共享逐层目标头：
每层只在降低真值 NLL 时才获得熵收缩奖励。若仍失败，再将 node 改为显式
`log-evidence + residual interaction` 双通道，分别保存可加证据与次序/依赖修正。
