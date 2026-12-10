# G01：果蝇连接组作为固定计算基底

状态：主 pilot 与多 seed 稳健性扩展已完成；WMT 阶梯未授权。

## 1. 问题

TreeHeap 当前把固定、有序的递归拓扑与可训练的 WRITE、FOLD、READ 和 Decoder
结合。MaleCNS 果蝇连接组提供另一种固定稀疏拓扑。G01 不假设生物拓扑优于
TreeHeap，而是检验一个更基础的问题：

> 在相同输入、读出、状态宽度和训练预算下，固定拓扑本身是否改变短序列保存、
> 延迟记忆和重复信号累积？真实果蝇拓扑的表现是否区别于保持度数的随机重连？

本实验不直接替换已有 TreeHeap checkpoint。已有 Decoder 已经适配原 TreeHeap
坐标，直接替换会把基底差异与协议失配混为一谈。

## 2. 基底

固定状态递推为：

\[
x_t=\tanh\!\left(W(0.6x_{t-1}+0.4B e_t)\right),
\qquad f_t=\mathcal N(Px_t).
\]

其中 `W` 固定，不接受任务梯度；`B`、`P` 是同 seed 构造的固定稀疏接口；
任务只训练等参数量的线性读出头。

四个 arm：

1. `fly`：MaleCNS v1.0 中确定性选出的高连接度诱导子图；
2. `rewired`：对 `fly` 的目标端点做确定性置换，置换前精确保留每个节点的
   入度和出度计数，聚合重复边后记录实际差异；
3. `treeheap`：相同节点数的完整二叉树，加双向 parent-child 和 leaf XOR-Butterfly
   边。它只是 TreeHeap-like 固定图，不等价于正式可逆 FOLD/UNFOLD；
4. `direct`：不经过图，用固定随机投影把完整输入压到相同 feature width，作为
   有信息直连上界，不宣称计算量匹配。

图 arm 使用相同节点数、feature width、token embedding、接口 seed、训练样本和
读出参数量。边数、稀疏乘法量和谱性质作为结果报告，不暗中强行匹配。

## 3. 三组旧问题

### G01-A：无 leaf 直通短序列 Echo

输入固定长度的离散 token 序列。Decoder 只能读取最后的 pooled graph state，不能
读取原 token、leaf 或逐位置 embedding。记录 test NLL、token accuracy、exact
sequence accuracy，以及 test feature/target 错配后的 accuracy。

### G01-B：延迟记忆

输入结束后继续执行 `0/2/4/8` 次零输入状态更新，再从状态重建原序列。记录各延迟
的 NLL、token accuracy 和 exact accuracy。该实验对应“记忆保存在运行状态里”的
动态规划视角，不等价于长期记忆系统。

### G01-C：重复信号累积

在固定长度输入中放入 `0/1/2/4/8` 个目标 token。只用独立训练集拟合“目标是否
存在”的线性读出，在受控 probe 上记录 logit margin 随重复次数的变化。它对应
F14 的相干累积问题，但不使用语言 token，也不证明语义。

## 4. 数据合同

- 来源：MaleCNS v1.0 `body-annotations` 与 `connectome-weights` Feather；
- 官方 SHA-256：annotations
  `2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2`；
- 官方 SHA-256：weights
  `e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1`；
- 保留规则：`superclass` 非空、`status != Glia`，且边的两端都被保留；
- 完整图预期：166,700 节点、25,582,938 条有向边、124,177,617 个聚合接触；
- pilot 子图节点数必须为 `2^k-1`，默认 `4095`，选择规则和结果哈希写入 manifest。

原始连接组只提供无符号接触计数。实验不把计数解释为真实突触效能，也不模拟
放电、递质、延迟、可塑性或生物时间。

## 5. 预注册判决

实现门：

- 官方文件哈希正确，完整图计数合同正确；
- 所有 arm feature 有限、非全常量；
- `no_edges` 产生精确零图状态；
- 同 seed 重跑 feature 与数据 split 一致；
- shuffle 后的任务表现明显下降，否则 Echo 结果不具输入因果资格。

观察判决：

- `fly > rewired`：只记录真实拓扑相对该重连对照的 pilot 优势；单 seed 不提升为
  生物拓扑优势；
- `fly ~= rewired`：支持“一般稀疏 reservoir 足以解释”的竞争假设；
- `treeheap > fly/rewired`：只支持当前递推与接口下的有序层级图优势，不外推正式
  FOLD/READ；
- 所有图都失败而 `direct` 成功：说明当前固定传播或 pooling 丢失任务信息；
- 所有 arm 都失败：先审计接口容量和读出训练，不进入 WMT。

只有 G01-A/B 具有非平凡可读信号并通过输入因果门，才预注册下一阶梯：真实 WMT
短句 Echo；该阶梯通过后才考虑小规模中英 seq2seq。G01 不授权直接进入全图语言训练。

## 6. 边界

G01 是计算基底对照，不是果蝇语言能力实验，不证明意识、语义或 TreeHeap 已完成。
真实图若获胜，还必须经过多 seed、独立接口 seed、多个子图选择规则和更严格的
degree/weight/spectral matched controls。

## 7. 主 pilot 观察（seed 13101）

该段是在第 1--6 节冻结后写入，不回改原判决：

- 官方文件 SHA-256、完整图 `166,700 / 25,582,938 / 124,177,617`
  合同和 `no_edges == 0` 均通过；
- delay 0 token accuracy：`fly 0.21098`、`rewired 0.04817`、
  `treeheap 0.25427`、`direct 0.85305`；
- delay 8 token accuracy：`fly 0.12744`、`rewired 0.02134`、
  `treeheap 0.25671`、`direct 0.85305`；
- delay 0 feature/target 错配后，三个图 arm 均接近随机准确率，输入因果门通过；
- 三个图 arm 的重复信号 mean logit 均不单调，G01-C 未获支持；
- 图 arm 的 exact sequence accuracy 均为 0，因此当前只证明部分 token 可读，
  不证明完整短序列已被保存。

主 pilot 允许做多 seed 稳健性检查，但尚不授权 WMT 或 seq2seq 阶梯。

## 8. G01-R 稳健性扩展预注册

本节在看到 seed 13101 结果之后、运行下列重复实验之前登记。因此它是验证性扩展，
不是主 pilot 的事前条件。

固定图、样本数、训练轮数和其他超参数不变，增加两组正交重复：

1. 固定 `interface_seed=13102`，数据/拆分 seed 使用
   `13102, 13103, 13104`；
2. 固定数据/拆分 `seed=13101`，接口 seed 使用
   `13103, 13104, 13105`。

报告每个 arm 在 delay 0/8 的 NLL、token accuracy、输入错配下降、presence accuracy
和重复单调性，并给出均值、标准差和逐配对胜负。稳健性判断不要求每个 seed 排名
完全相同，但只有 `fly > rewired` 在至少 5/6 个新增配对中成立，才把“真实拓扑优于
当前重连对照”升级为可重复的 pilot 证据。`treeheap > fly` 同理只描述这个固定递推，
不外推正式 TreeHeap FOLD/READ。

## 9. G01-R 结果

按 7 个独立的 `(data_seed, interface_seed)` 配置统计均值与样本标准差：

| arm | delay 0 NLL | delay 0 token acc | delay 8 NLL | delay 8 token acc |
| --- | ---: | ---: | ---: | ---: |
| `fly` | 3.928054 +/- 0.032606 | 0.208014 +/- 0.004318 | 3.774095 +/- 0.030282 | 0.132578 +/- 0.007894 |
| `rewired` | 4.146621 +/- 0.037425 | 0.078484 +/- 0.058224 | 4.113461 +/- 0.005832 | 0.021254 +/- 0.003457 |
| `treeheap` | 3.782881 +/- 0.033547 | 0.250523 +/- 0.004663 | 3.574926 +/- 0.016738 | 0.256272 +/- 0.002674 |
| `direct` | 0.577082 +/- 0.017923 | 0.847909 +/- 0.008528 | 0.577082 +/- 0.017923 | 0.847909 +/- 0.008528 |

逐配对结果：delay 0/8、NLL/token accuracy 四种比较下，`fly > rewired`
均为 `7/7`，`treeheap > fly` 也均为 `7/7`。因此真实 MaleCNS 拓扑相对当前
重连对照的优势具有可重复 pilot 证据；当前有序 TreeHeap-like 图在相同递推和接口
下仍更强，并且 delay 8 的 token accuracy 没有下降。

边界同样清楚：三个图 arm 的完整序列 exact accuracy 仍为 0；presence accuracy
都在约 0.48--0.50，重复信号 logit 单调性均为 `0/7`。所以这个结果支持“固定拓扑
影响部分 token 的可读性和延迟保存”，不支持“果蝇图已经形成语义、组合恢复或重复
信号累积协议”。`direct` 的显著上界还说明主要信息损失发生在固定传播和 pooling，
不是输入任务本身不可学。

六个新增配置因执行脚本重复段被各运行两遍。第二遍不计入独立配置统计；对应 JSON
的数值最大差异不超过 `9.54e-7`，作为 CUDA 浮点重跑审计保留。

下一步不直接上 WMT。更有信息量的实验是控制边密度和谱半径，并把只读线性头升级为
位置感知或集合不变的可训练 READ，区分“拓扑保存能力”与“当前 pooling 读不出来”。
