# 真实 GPU 中断续训验证（通过）

Writer: Flash-01（职责：大副 / 施工），2026-11-15
授权：工程师显式指令 2026-11-15。**注意**：`bridge/tasks/2026-11-15-key-joint-gpu-verify/task.md`
中 Cen-01 的签字栏仍空，本次运行依据是工程师指令，不是该签字。

## 状态

io nio-taskd **728**，2026-11-15 15:05:39–15:08:25 UTC，exit 0，**165.9 秒**。
前一次 **727 失败**（151.9 秒，无结果产生），记录在 `../20261115-r1/task-727-failed.log`。

## 结果：通过预登记条件

预登记条件（`logic/key_conditioned_joint_gpu_verify.config.json`，状态
`registered_before_run`）：`max_abs_diff == 0`。

| 阶段 | 读数 |
|---|---|
| baseline | 0 → 20,000 步不间断，存 `baseline.pt` |
| 中断 | 子进程 `child_returncode = -9`（SIGKILL），首次周期落盘后 **3.107 秒**被杀 |
| 续训 | `restore_checkpoint` 取回 **step = 1,738**，续到 20,000，存 `resumed.pt` |
| 比较 | baseline 20,000 vs resumed 20,000，固定探针 **256 条** record，**`max_abs_diff = 0.0`**，`passed = true` |

中断是真实的：子进程在训练中途被 SIGKILL（非正常退出），续训从周期 checkpoint 的
step 1,738 恢复，最终预测与不间断跑在逐位上完全相同。

## 与登记值的一处偏差（如实记录，不回改 config）

config 里 `interrupt_at_step` 登记为 `10000`，**实际中断在 step 1,738**。
原因：`segment_checkpoint_seconds = 5`，子进程首次周期落盘发生在约第 1,738 步，
父进程在落盘后 3.107 秒即 SIGKILL，因此中断深度由落盘节奏决定，而非 10,000。

- `pass_condition` 只依赖 `max_abs_diff == 0`，不依赖中断深度，**通过判定不受影响**。
- `phase_resume` 额外校验 `0 < restored_step < steps`，因此"跑完再退出"无法冒充中断。
- **不在看到结果后回改 `interrupt_at_step`**（那属于结果后调参）。若需更深处的中断
  （如 50% 深度），应另开一次预登记运行。

## 数据划分与 r1 完全一致（已核验）

| split | SHA-256 |
|---|---|
| train | `b50f5c0684f7f38e18c5c0e0806cc970656dcd6bf2316e1803d18ef99523e921` |
| valid | `617a1a3a500706d86b88f961b5bc3bd8b105e772ed6a418d074ce14d3a4f0cbd` |
| test | `567a5cc2c8bd3e70fe70dde519776827489cb537576e22bd4987b37c683ab9fb` |

`scanned = 10887`、`prior_digests = 768`，与 `../s3_key_joint_medium_gate/20261115-r1/summary.json`
及其 preflight **逐字段相同**，满足 config 中 "reuse the 20261115-r1 splits exactly"。

（对照：gpu_gate r1/r2 用的是旧的 512/128/128 划分，哈希为 `a596d815…` 等，
与本组不同，属预期。）

## 727 失败与修复（结果产生前完成）

两个实现 bug，均在 727 未产出任何结果时修掉：

1. 轮询顺序：父进程先查 `proc.poll()` 再查 checkpoint 文件，子进程"跑完→存盘→
   SIGKILL 自己"被误读为"提前退出且无 checkpoint"。
2. 落盘节奏：`segment` 段沿用 config 的 `checkpoint_seconds = 1800`，唯一落盘点在
   end_step，**根本不存在中途 checkpoint 可杀**，"中断"退化为"跑完再退出"。

修复：轮询先查文件；config 新增 `segment_checkpoint_seconds = 5` 并在
`revision_note` 中写明该变更发生于任何结果产生之前，**阈值、划分、预算与通过条件
均未改动**。

## 运行环境与指纹

- 主机 `io`，功率上限 270W（`health_start` 与 `health_end` 均为 270.0），无质量早停。
- `summary.json` SHA-256：`42cc6cd033c431dde735f5e07f48f3502293f0f47f818a0d0e87e7e7d3be7cd8`
- `source_sha256` 登记四份：`s3_key_joint_resume_gpu.py`、`s3_key_joint_core.py`、
  `s3_key_joint_train_loop.py`、`key_conditioned_joint_gpu_verify.config.json`。

## 未覆盖（本项不证明什么）

- 只测 `qk_keys` 一臂、单 seed、256 条探针；不覆盖 `qk_quadratic`。
- 不涉及注意力梯度、打乱权重对照、容量匹配、新未触碰 test——那些是 config 中
  另外两项与独立任务。
- **不构成十天正式训练的授权**，也不构成独立复核；按 `bridge/roles/README.md`
  规则 6，实施者 Flash-01 不能自审，仍需二副复核。
- 不证明研究结论，不比较任何 score 公式优劣。

## 文件

- `summary.json`（四阶段完整读数与全部指纹）、`task-728.log`
- 失败记录 `../20261115-r1/task-727-failed.log`
- 代码 `../../../src/s3_key_joint_resume_gpu.py`；配置 `../../../logic/key_conditioned_joint_gpu_verify.config.json`
- `baseline.pt` / `segment.pt` / `resumed.pt`（各约 100 MB）留在 io 对应目录，未回传
