# 按记录聚类的配对重采样（对 20261115-r1 的追加分析）

Writer: Flash-01，2026-11-15
来源请求：`bridge/handoffs/2026-11-15-cen01-flash01-key-joint.md` 第 1 条
性质：**CPU 追加分析**，只读取已存证据；无 GPU、无训练、不修改原文件。

## 为什么做

原 `paired_vs_reference`（`src/s3_key_joint_medium_gate.py:101`）在 1,024 个
token 正误上逐项重采样，而同一 record 的左右两个 token 不独立。
`evaluate()`（`:80`）把 `[512, 2]` 摊平，因此 token `2i` 与 `2i+1` 属于同一
record —— 独立单元应是 512 个源记录。

## 方法

- 输入：`../20261115-r1/summary.json` 的 `arms[*].splits.test.correct`
- 单元：512 record，每单元 2 token；对照臂 `identity`
- bootstrap：2,000 次，seed `20261115`（与预登记 config 一致）
- 同时报告 token 级（复算原方法）与 record 聚类级
- 脚本：`../../../src/s3_key_joint_paired_cluster.py`

## 结果

### 对 identity（test，n=1,024 token / 512 record）

| arm | 层级 | 点估计 | 95% CI | 是否排除 0 |
|---|---|---:|---|---|
| fixed_mix | token | 0.0000000 | [0.0, 0.0] | 否 |
| fixed_mix | record | 0.0000000 | [0.0, 0.0] | 否 |
| uniform_keys | token | 0.0009766 | [0.0, 0.0029297] | 否 |
| uniform_keys | record | 0.0009766 | [0.0, 0.0029297] | 否 |
| qk_keys | token | 0.0009766 | [0.0, 0.0029297] | 否 |
| qk_keys | record | 0.0009766 | [0.0, 0.0029297] | 否 |
| qk_quadratic | token | 0.0009766 | [0.0, 0.0029297] | 否 |
| qk_quadratic | record | 0.0009766 | [0.0, 0.0029297] | 否 |

两级区间**完全相同**。原因可核：全部分歧都落在单个 token 上（每条 record
至多一个 token 不同），此时按 record 或按 token 重采样的分布一致。因此
Cen-01 第 1 条的修正**不改变本轮结论**——但记录层级现在是按 512 record
算的，符合要求。

### 等参注意力对照：uniform_keys ↔ qk_quadratic

两臂参数量同为 `6,293,504`、同一键初始化与同一 reader，**只差加权方式**
（固定 0.25 等权 vs 输入相关 score）。

| 层级 | 点估计 | 95% CI | 是否排除 0 |
|---|---:|---|---|
| token | 0.0000000 | [0.0, 0.0] | 否 |
| record | 0.0000000 | [0.0, 0.0] | 否 |

**两臂在 test 上的 top-1 正误 1,024/1,024 完全一致。** 这是目前唯一
容量匹配的注意力对照，读数是零差异。

### 容量不匹配对：qk_keys ↔ qk_quadratic

参数 `8,390,656` vs `6,293,504`，record 级点估计 `0.0`、CI `[0.0, 0.0]。
即使有差异也不能只归因 score 公式，故单列并标注 warning。

## 观察（不作结论）

1. 聚类修正后结论不变：所有配对 CI 都含 0，**没有任何两臂在该指标上可区分**。
2. 等参对照给出零差异——在当前 reader、当前数据、当前指标下，**输入相关加权
   没有带来 top-1 收益**。这与注意力已非惰性（`std_within 0.0627 / 0.0048`）
   并存：权重确实动了，但正误判定没变。
3. 天花板仍在：五臂 test 落在 `0.994141–0.995117`。

## 限制

- **文档级聚类仍未核实**：`select_pairs` 无文档 ID，同一源文档可能产生多条
  record，无法分组。记录于 JSON 的 `document_level_clustering` 字段。
- 单 seed、每侧单 token、test 已被查看讨论（后续迭代需新 test）。
- 本文件不主张任何公式优劣；按 Owner 规则，未达门槛只记录并复核。

## 文件

- `paired_cluster.json`（完整结果）
- 脚本 `../../../src/s3_key_joint_paired_cluster.py`
- 原始证据 `../20261115-r1/summary.json` **未被修改**
