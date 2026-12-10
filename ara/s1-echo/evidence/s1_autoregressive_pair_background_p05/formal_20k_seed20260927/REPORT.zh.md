# P05 连续二元生成正式报告

## 实验回答什么

本实验删除 P04 的 pair codebook，只保留一个共享词表 softmax，并按以下顺序自由生成：

```text
BOS -> token_a -> token_b -> EOS
```

每一步的输出会作为下一步输入。实验比较同一批 pair 状态在 20,000 次二元下坠前后的
TreeHeap 背景，判断背景增长是否改善连续二元生成。

## 物料

- io taskd：`622`
- 固定 seed：`20260927`
- build pair occurrences：20,000
- held-out pair occurrences：10,000
- held-out unseen exact pairs：3,927
- vocabulary：512 tokens + EOS
- Decoder：单 GRU、单共享词表 softmax
- 自由生成上限：8 tokens

## 主要结果

| 指标 | 初始背景 | 20K 后背景 | 变化 |
|---|---:|---:|---:|
| 首词准确率 | 55.120% | 55.260% | +0.140 pp |
| 第二词准确率 | 54.640% | 54.530% | -0.110 pp |
| 首词正确时第二词准确率 | 96.099% | 95.965% | -0.135 pp |
| 前两个 token 完整命中 | 52.970% | 53.030% | +0.060 pp |
| 未见 pair 完整命中 | 31.856% | 32.340% | +0.484 pp |

最终背景的 EOS 命中率为 100%，触顶率为 0，中位生成长度为 2，相邻重复率为
2.71%。因此结果不是靠不停止或输出长串偶然撞中 pair 得到的。

## 控制

| 条件 | 前两个 token 完整命中 |
|---|---:|
| final full state | 53.03% |
| route only | 17.57% |
| shuffled training states | 0.43% |
| post-hoc zero state | 0.00% |
| post-hoc shuffled state | 0.12% |
| position-frequency baseline | 0.44% |

这说明完整 pair state 对连续读出具有强因果贡献，信息主要不在离散叶路由本身。

## 判定

- P0 合同与有限性：通过
- P1 pair exact 微增：通过，但幅度仅 +0.06 pp
- P2 条件第二词改善：失败
- P3 超过控制：通过
- P4 EOS/长度健康：通过
- P5 输入因果：通过

预注册要求 P1 与 P2 同时通过。因此：

> **“20K 二元下坠改善连续二元生成”不受支持。**

同时得到一条新的正证据：

> 完整 pair state 可以由单 softmax 自回归 Decoder 连续读成两个有序 token，且对训练中
> 未出现过的精确 pair 组合仍有 32.34% 命中率。

这不是背景增长收益。初始背景已经包含大部分可读信息；20K 更新几乎没有进一步改善。
错误主要发生在第一个 token 或左右顺序的确定，因为首词一旦正确，第二词约 96% 正确。

## 结论边界

本实验不是翻译、长文本语言模型或端到端私有协议证据。pair state 由语料统计构造，
Decoder 接受监督训练。它证明的是连续词表读出的可行性及输入因果性，不证明当前在线
背景更新算法有效。

