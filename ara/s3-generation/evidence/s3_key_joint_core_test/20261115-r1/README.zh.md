# 第五臂 CPU 梯度断言测试证据

Writer: Flash-01（职责：大副 / 施工），2026-11-15
请求来源：`bridge/handoffs/2026-11-15-cen01-flash01-cluster-review.md` 第 1 条
（「第五臂梯度测试已见 commit `3c214e1`，请提供测试执行环境与输出作为证据」）

## 环境与命令

见同目录 `test_output.txt`（原样保留）。要点：

- 主机 `io`，Python `3.10.12`，torch `2.12.0+cu130`（`cuda available=True`，但本测试只构造 CPU 张量）
- 工作目录 `/home/nio/log/holds/SameTime/ara/s3-generation/src`
- 命令 `python3 -m unittest test_key_joint_core -v`
- 结果 `Ran 3 tests in 0.143s` / `OK` / exit `0`
- 未提交任何 taskd 任务，未启动任何 GPU 训练

## 源码指纹（与提交一致）

| 文件 | SHA-256 |
|---|---|
| `src/test_key_joint_core.py` | `3b7411c53f7edc64d6677a2099d56718f2db9327fc2eed7f0aaff67b7274a995` |
| `src/s3_key_joint_core.py` | `9d84201b19ddea02e551decbf00d1d62a0bf5b950d6774fd2a1bb08cd0a6dcad` |

`s3_key_joint_core.py` 的指纹与 SameTime `9d79eb0` 中登记的一致，说明测试跑在已提交的核心实现上，没有本地漂移。
`test_key_joint_core.py` 的指纹与 `3c214e1` 提交的一致。

## 本次实际覆盖

`test_shapes_and_gradients` 遍历 `ARMS`（现为五臂），因此 `qk_quadratic` 被纳入：

1. 输出形状与原始输入一致；
2. 权重沿最后一维求和为 1；
3. reader 反传后梯度存在且有限；
4. **新增断言**：`qk_keys` 与 `qk_quadratic` 的 `keys` 梯度存在且有限；
5. **新增断言**：`qk_quadratic` 的 `query_projection` 与 `key_projection` 梯度为 `None`，即二次 score 只用原始 keys、两个投影保持冻结，与注册契约一致。

另有 `test_fixed_mixing_inverse`（正交混合可逆）与 `test_bad_shape`（形状校验）通过。

## 未覆盖（如实列出）

- 本测试是 **CPU 单元测试**，不验证 GPU 中断续训、不验证训练收敛、不验证任何研究指标。
- 不覆盖 `s3_key_joint_train_loop.py`、`s3_key_joint_gpu_gate.py`、`s3_key_joint_medium_gate.py`。
- 不覆盖 `core.py` 的算法设计本身是否合理——按职责分层，那属于二副的审查范围。
- 单进程单次执行，未做多 seed 或跨平台复现。

## 与后续的关系

按 `cluster-review.md` 第 1 条，本证据用于补足 `3c214e1` 的执行记录；模型无需重训。
GPU 侧的中断续训、容量对照与独立复核仍按 `bridge/tasks/2026-11-15-key-joint-gpu-verify/task.md` 与
`cluster-review.md` 第 4 条的清单另行登记，本目录不构成那些项的通过证明。
