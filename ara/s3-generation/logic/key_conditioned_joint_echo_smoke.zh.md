# Key 条件联合变换：单层 Echo Smoke 合同

状态：准备中。本文和配套 JSON 是候选合同，不是可运行 runner，也不是已完成的实验。尚未提交任务或产生结果。

## 问题与边界

在相同真实文本、输入表示、参数预算与评估合同下，观察两个已有的左右隐态经一次联合矩阵变换后，attention/keys 如何影响输出的可读性和逆向恢复。输入左右在实验数据中已经分开；本 smoke 不证明从单个混合父状态自动发现边界，也不测试递归、翻译、生成或语义能力。

此前可逆 lifting 使用 parent + 保存的 detail；可逆通信 kernel 使用顺序耦合。两者是参照，不是本次输入相关联合矩阵方案的既有证据。既有 64 维投影四臂 next-token 实验也不是 512 维直入或本候选的证据。

## 已有配置能力

`src/s3_pretrained_qk_runner.py` 使用 argparse 提供 snapshot、corpus、out、steps-per-arm、train-size、valid-size、test-size、batch、seed；模型维度及四组 arms 在代码中固定，不是通用配置管理器。`s1_pretrained_matrix_view.py` 支持 original、constant、sincos 输入视角。历史 lifting 和 Butterfly 分别提供可复用对照思路；本合同的配置加载、验证、变换、逆向 reader 和 echo runner 尚未实现。

## 输入及可观察基线

- 采用 Marian `Helsinki-NLP/opus-mt-en-zh` 的冻结输入表与同一 snapshot tokenizer；预检 revision、文件哈希、ID 对齐与特殊 token；保留缺少 sacremoses 时归一化行为及预训练语料重叠未知等限制。禁止凭表形状单独声称完全匹配。
- hidden 维度 512，不加 512→64 投影。第一轮每侧各一个非特殊 token，直接查表作为单侧 hidden，不把 token 与自然语言词等同。后续多 token side encoder 单独立项；本轮不能检验多词袋或句内边界发现。
- 从真实 NioClean 英文侧抽取相邻 token 对，以源文本身份在 token 窗口提取前划分，记录来源行及 split 哈希；排查重复和跨 split 重复，文档级与近重复限制单列。目标 train 512、valid 128、test 128 对；不足则失败并报告，不静默补充或回退合成数据。
- 固定共享 echo reader：以冻结 embedding 表的候选行做余弦近邻，排除特殊 token，逐侧 top-1、top-5 和原始目标排名；处理零范数或非有限值时显式报错。先测原始输入可读率；近邻基线不是学习式 reader，也不能保证混合向量的语义读出。

## 待实现算法：数组与组别

维度 `d=512`，batch `8`，拼接 `x=[left;right]` 为 `[batch,1024]`。所有组都保留完整输出 `[batch,1024]`，截前后各 512 作输出左右；未添加截取网络。以下是固定一颗 seed 的候选实施配置，必须以实际证据为准。

1. `identity`：`M=I`，`y=Mx`。
2. `fixed_mix`：种子固定生成一个可逆正交矩阵 `M`，`y=Mx`；存 seed、矩阵哈希与正交误差。此为固定数值对照，不代表学习到的语序。
3. `uniform_keys`：4 个共享、固定的 Key 矩阵 `K_i=I+0.01*B_i`，`B_i` 为确定 seed 生成的标准正态矩阵；`weights=[0.25]*4`，`M=sum_i weights_i*K_i`。记录实际矩阵范数和条件数，不假定可逆。
4. `qk_keys`：与第 3 组逐元素相同、冻结的 `K_i`；计算 `scores_i=x^T K_i x / sqrt(1024)`，`weights=softmax(scores)`，`M=sum_i weights_i*K_i`。该分数是候选二次型，不是声称等价于 Transformer 标准 QK；记录 attention 的熵、输入间差异及数值稳定性。

前向 Key 不训练，先隔离权重是否输入相关；score 没有可训练参数。条件矩阵随输入变化时，记录批次每样本的权重和条件数；不根据预测否定或宣称可恢复。第 1、2 组不声称与候选组具有相同参数数量；报告参数量、FLOPs 估计和时间。

## 两种逆向信息合同

- A `with_weights`：提供每样本正向 weights，重建相同 M，使用数值线性求解 `M x = y`；identity/fixed 对照使用对应矩阵。条件数、求解失败与异常独立记录，不丢弃失败样本。附带 weights 作为额外信息明确计入，不与 B 视作等价信息预算。
- B `without_weights`：只给 y、keys 和固定合同，独立训练同构 MLP `1024→1024→1024`（GELU）预测 x。每组独立模型，同 seed 初始化、AdamW lr=0.001、batch=8、100 更新、无提前停止；输入均为各组 y。B 是一个明确的学习式基线，不能以其失败证明不存在其他逆解。固定 identity/fixed 组也使用相同训练 reader；不提供样本级正向 weights、M 或输入。
- 单样本或批次匹配；无正向随机 dropout 或状态变化。各组独立固定初始化，生成相同 Key 和数据；评估前模型切到 eval 模式。暂不引入训练 Key、训练 attention 或联合优化，以先观察可识别的单层机制。训练 target 仅为对应的 x，loss 为均值 MSE；echo 使用同一冻结观察器，不以 test 调参。

## 指标与 smoke 门

- 审核运行完整性：每组确有 100 次更新、finite loss/gradient/output、冻结表无梯度、正确形状、配置与文件哈希、split 不重、记录日志和检查点；异常不能标为成功。
- A 的重建逐样本 max-abs、RMSE、条件数分布、求解失败数；B 同样记录 train/valid/test 的重建误差，并与输入为零预测、identity 对照比较。先报告观测值，不预设新方法必须优于基线。
- 输入、变换后左右及 A/B 恢复后左右的 echo top-1/top-5、目标 token 排名和跨侧命中；相同左右 ID 只统计重建，不当成跨侧泄漏样本。报告置信度与覆盖，区分近邻读出和独立概率。测试数据不用于选模型或参数。
- attention 熵及权重在不同输入上的分布、M 的奇异值或条件数、变换前后范数、单组时间、参数数与 GPU 温度/显存/功率上限；用变换组和等权组的差异判断是否值得继续观察，不以波动早停。
- smoke 是可运行性/数值/数据路径门，不宣称优劣或词袋分割成功；本合同预注册这些测量与极小预算，阈值和资源预估若修改必须在结果前说明并保留版本。正式比较需更大固定预算、多 seed 和独立验证。

## 实施前检查与证据

1. CPU 确定性小矩阵测试手算及 batch einsum、形状、softmax、solve、异常与 Key 哈希；训练/验证/测试文本划分与 tokenizer 映射测试。
2. 检查 io 的 taskd 队列、驱动、显存、270W 功率上限、模型 snapshot、存储和语料；不得更改其他任务或自动提高功率。
3. 先估算 4×1024×1024 FP32 Key 与 per-sample矩阵、SVD/solve 的内存时间；不通过则记录阻塞并重订配置，不擅自降维。
4. 真实语料 smoke 经 taskd 执行并保存配置快照、源/模型/语料哈希、数据清单与 split 哈希、日志、各项指标及恢复所需 checkpoint；不保存语料大文件或不必要的模型副本。实测冻结/梯度与 checkpoint 重载一致性。
5. ARA evidence 根建议 `ara/s3-generation/evidence/s3_key_conditioned_joint_echo_smoke/`，运行目录使用唯一 run ID，不覆盖旧结果；结果未产生前不得标记通过或推荐最佳组合。

## 明确未决

矩阵 Key 的上述匹配只是初始实验配置；keys 学习、对称 FOLD/READ、动态 weights 的其他逆法、联合 echo 目标、多 token 的有序编码和语法类 Key 都留到结果后研究。若用户要求先审阅伪码，未获确认不得启动训练。
