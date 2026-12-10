# F19 冻结验证解释

有效运行：

- task 442：代数、坐标、UP 与 source-count 共享读出；
- task 443：F18 manifest 的 21 个表达族 leave-one-family-out 语义读出。

任务 440/441 的结果保留作报告合同修订记录；最终 source-count 汇总以 task 442 的
`smoke_seed13001_r2` 为准。

## 已支持

1. 当前 N 算子在真实 checkpoint slots 上随递归深度放大 root 坐标；M/R 的 root RMS
   明显更稳定。
2. N 的计数信息没有消失：逐深度单独线性头仍可达到约 `0.999` R2；损失主要出现在
   无 depth-id 的共享读出。
3. M/R 的原始 FOLD parent 对完整留出的目标表达族有更好的线性排序可读性，M 相对 N
   AUROC `+0.0491`，且 shuffled-label/parent-shuffle 对照回落到约随机水平。

## 尚未支持

1. M/R 没有改善共享概率 BCE；当前概率标定仍不可用。
2. 现有 UP/READ 后的语义 AUROC 没有改善。它们是按 N 坐标训练的，冻结替换不是公平的
   产品比较。
3. M 同时改变尺度和不等长子树权重，不能把观测增益全部归因于量纲或尺度。
4. 没有执行匹配 seq2seq，因此没有翻译质量、生成质量或产品 FOLD 结论。

## 下一实验

先用 `pair_mean=(l+r)/2` 分离尺度与 support weighting；再从同一个 pre-protocol
checkpoint 对 N/M 做固定步数、同数据、同初始化的 UP/READ 匹配训练。质量曲线只观察，
仅在 OOM、CUDA/Xid、NaN/Inf、checkpoint/evidence 损坏或 step 不前进时停止。
