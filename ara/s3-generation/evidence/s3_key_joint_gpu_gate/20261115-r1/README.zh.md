# 单层 Key 联合 GPU 工程训练门

Writer: Trinity / Cen-01 (Codex)

io nio-taskd 721，2026-11-15 10:10:59–10:12:43 UTC，进程 exit 0，104.5 秒；四组各 10000 步。用户要求执行 GPU 任务直到结束，本任务为有限步数的工程训练门，不是十天正式对照；taskd timeout 实际配置 86400 秒，不应描述成无超时。GPU 观测功率上限 270W，末步记录温度 63–65°C。未设置中途质量早停。

采用冻结 Marian 512 维表，真实 NioClean 英文侧，从先前 smoke 相同方法获得 512 train、128 valid、128 test token 对；valid 与旧 smoke 重叠，test 未评估。每侧一个 token，不是多词袋或翻译。单 seed；组间可训练参数 2.10M、2.10M、6.29M、8.39M 不匹配。训练目标为 MSE + 冻结表 cosine logits 的 CE（温度 0.1），不同于先前 MSE-only smoke；不可归因到单一因素。

| arm | 更新步数 | validation token top-1 | validation hidden RMSE | 重载输出 max-abs |
|---|---:|---:|---:|---:|
| identity | 10000 | 1.000000 | 0.09310 | 0 |
| fixed_mix | 10000 | 1.000000 | 0.09435 | 0 |
| uniform_keys | 10000 | 0.996094 | 0.15872 | 0 |
| qk_keys | 10000 | 0.996094 | 0.15783 | 0 |

验证 top-1 为每侧单 token 的全词表 argmax；不是联合词袋准确率、未触碰测试结果或普遍泛化。末步 loss 为训练批次的瞬时值而非完整曲线。三份 runner/core/train-loop 本地 SHA-256 与 summary 中记录一致；checkpoint 在远端，未复制模型或语料。

## 未完成门禁

- 前次 CPU 小模型的断点续训一致性测试通过；本任务只测最终 checkpoint 加载后预测一致，**没有实际中断并恢复 GPU 训练**。
- 无独立新 test、数据清单/近重复完整审计、连续验证曲线、attention 分布及参数梯度变化记录、容量匹配控制或独立审查；未构成 medium gate 的全部验收。
- 目标主要重建已预先分开的输入，不证明从混合父状态发现边界；不能依此启动或宣称十天正式对照完成。
- tokenizer 报缺少推荐 `sacremoses`；实际归一化行为与预训练完全一致性未知。无质量排序或性能优势结论。

文件：`summary.json`、`task-721.log`；代码为 `../../../src/s3_key_joint_gpu_gate.py`、`s3_key_joint_core.py`、`s3_key_joint_train_loop.py`。checkpoint 留在对应 io 目录。
