# TreeHeap 背景落点正式报告

Claim: `S1-TH-BACKGROUND-C01`  
正式任务: io task 456  
后验审计: io task 457  
状态: **BG2 点估计支持；统计强度有限；soft annealing 分叉未解决**

## 问题

在不绑定当前句子、不添加 n-gram 负重的情况下，仅根据长期语料中的
token-context 统计建设固定 TreeHeap 落点，并测量这些落点是否保存了可用的
背景关联。

这里的“背景”只指静态词汇关联，不等价于事实知识、世界模型、逻辑推理或
生成能力。

## 数据与结构

- WMT massive 英文侧前 200,000 行。
- 180,000 行建设，20,000 行 held-out。
- 8,192 个目标 token，4,096 个上下文 token。
- 窗口 4，TreeHeap 深度 10，3 个 Poisson bootstrap seed。
- 外部评价使用 SimLex-999；其标签不参与落点建设。

## 实现审计

第一次正式任务 452 暴露了 route/leaf 合同错误：soft responsibility 坍缩后，
代码用中位数生成 hard child，但没有把这个强制分裂同步到公开 route。该任务
保留为失败证据，不用于正式结论。

修正版在强制分裂时把 route 写成对应 one-hot 路径。修复前后 hard-tree NLL
完全复现，说明修复没有更换树，只统一了两个落点定义。

## 正式结果

| 指标 | TreeHeap | 随机树 | 全局/其他基线 |
|---|---:|---:|---:|
| held-out NLL，3 seed 均值 | 6.4483 | 6.6039 | 全局 6.7758 |
| bootstrap 分区稳定性 | 0.0401 | 0.00137 | - |
| SimLex Spearman，345 对 | 0.1797 | 0.0210 | 频率 0.1236；Hellinger 0.0483 |
| leaf utilization | 0.9883 | - | - |
| occupancy entropy | 0.9888 | - | - |

预注册 BG2 点估计门全部通过。BG3 未通过，因为同语料 1,500-step SGNS 的
SimLex rho 为负，无法形成有效的正相关保留率基线。

## 不确定性

对 345 个 SimLex pair 做 5,000 次配对 bootstrap：

- TreeHeap rho 95% 区间：`[0.0732, 0.2783]`。
- TreeHeap 减随机路由：`[0.0064, 0.3054]`。
- TreeHeap 减频率基线：`[-0.0979, 0.2071]`。

因此 TreeHeap 相对随机的增益在本审计中保持为正；相对频率的增益点估计为
正，但区间跨 0，尚不能称为稳健超过频率模型。

## 分辨率

不使用 SimLex 标签、只按 held-out NLL 选择深度时，NLL 从深度 1 的
`6.6727` 单调降到深度 10 的 `6.3831`，因此独立规则选择深度 10。该深度的
SimLex rho 为 `0.1779`，与正式结果一致。SimLex 自身在深度 4 达到较高的
`0.2066`，但这是后验观察，不作为选模结果。

## 关键缺陷

三个 seed 分别有 `934/929/920` 个内部节点触发强制二分，约占完整深度 10
树内部节点的九成。这说明当前有效结构主要来自“共现主方向 + 确定性平衡分割”，
而不是 soft annealing 自然形成的稳定双分支。

可读邻居也呈混合状态：`computer`、`people`、`government` 出现部分合理背景
邻居，而 `bank`、`doctor`、`school` 仍有明显噪声。

## 结论

本实验支持建设静态 TH 落点：它们能够预测未见上下文，并保存弱但可测的人类
词义排序，因此达到 BG2 点估计。它不支持“背景知识已经完整形成”，也不支持
当前 soft annealing 协议已经解决。

下一步仍不添加 n-gram 负重。先修复责任概率坍缩，减少强制分裂比例，并建立
成熟的正相关 SGNS/PPMI 基线；然后在独立词义 benchmark 上复验。只有静态落点
稳定后，才进入 context 负重与多义词动态落点。
