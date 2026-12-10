# IDEA-007 冻结预训练 embedding 与矩阵视觉

状态：准备中；正式训练未启动。用户授权正式训练累计最多 72 小时，准备与 smoke 单独计时。禁用下坠 embedding；不把下一 token 预测称为翻译。

## 实验候选

- A 冻结预训练输入表、原序输入；B 同一表、4 原序加 4 重排列、常数混合；C 同一表和排列、尺度匹配的三角系数。每格完整向量，不按维度组切割。D 同 tokenizer 及同表形状的随机初始化可训练表、原序输入；D 更新参数更多，不能解释成纯预训练质量的因果差异。
- 同数据、同模型、投影层及下游初始化、批次、更新次数。位置输入统一，不能将位置编码效应与矩阵输入混同。须核对实际 padding、特殊 token 处理和目标是否一致。
- C 每行系数以明确方式匹配 B 的 L2 范数；记录系数、索引、输入向量范数与冲突项。等系数范数不等于等输出范数，不声称完全隔离频率。
- 基于独立文本身份确定 train/valid/test；检查完全重复，报告近重复与文档级泄漏限制。采用模型配套 tokenizer；未知预训练数据重叠不可断言为零。
- checkpoint 保留所有模型、优化器、随机状态、数据游标、wall-clock 累计，检查中断续训和同输入输出；记录模型及 tokenizer 哈希、语料清单、GPU 温度与 270W 上限、日志、逐组预算和观测曲线。
- 先自动核验 embedding 被冻结且其他模块梯度有限、矩阵精确与真实语料 smoke；smoke 后重置模型和优化器。固定预算，质量波动不停；异常仅在 OOM、CUDA/Xid、非有限数、功率限制解除或证据损坏时处理。

## 待完成

确认本地 Helsinki-NLP/opus-mt-en-zh 权重与 tokenizer 的 revision、输入表身份、许可及其与预训练暴露的可比性；适配训练脚本并测试；正式训练前固化每组预算与时长机制。72 小时到期仍未完成时须向用户请求决定，不自行延长或终止；邮件由基础设施负责。

2026-11-04 盘点：io 的 transformers 版本为 5.9.0；模型卡 main 声明 Apache-2.0，来源 https://huggingface.co/Helsinki-NLP/opus-mt-en-zh/blob/main/README.md 。本地模型文件分布在两个不同 snapshot，不能直接混用并声称 revision 匹配；需获取选定 snapshot 的完整清单并验证权重、词表、source.spm 同源及 tokenizer 映射。模型卡为翻译模型，预训练语料与待用数据的潜在重叠尚未排除；目标语言标记与 source 特殊 token 必须通过实际 tokenizer 检验。

离线 tokenizer 预检：snapshot `408d9bc410a388e1d9aef112a2daba955b945255` 的 MarianTokenizer 可加载，词表大小 65001，示例英文能编码；环境提示缺少推荐依赖 `sacremoses`，因此不能据此声称归一化与预训练完全一致。权重表形状及 ID 一致性仍待实测。

当前 transformers MarianTokenizer 源码表明缺失 sacremoses 时标点归一化退化为恒等函数，且 SentencePiece ID 不可直接充当 Marian 词表 ID。io 的系统 pip 在读取 requests 的 dist-info 时遭遇权限错误，未对系统环境作安装或权限修改；正式版本必须固定实际归一化行为并测试，不应静默假定与模型默认预处理等价。

同 snapshot 的 `pytorch_model.bin` 已用 `torch.load(weights_only=True)` 离线读取：shared、encoder 和 decoder 的 token embedding 条目形状均为 `(65001, 512)`，与 tokenizer 词表大小一致。形状匹配只是必要条件，并不能证明预处理、token ID 语义或权重与词表来源完全一致；尚需验证 revision 与冻结训练路径。

进一步检查：这三个 embedding 张量逐元素相等，shared 表全为有限数。编码归一化及版本来源仍须单独核实；这不是训练 smoke。

官方模型目录 https://huggingface.co/Helsinki-NLP/opus-mt-en-zh/tree/408d9bc410a388e1d9aef112a2daba955b945255 显示该 revision 同时列有 pytorch_model.bin 与 source.spm，且标注 Apache-2.0；这支持它们属于同一 revision，但仍应比较官方对象哈希，不能仅依据本地路径判定完整性。

本地缓存内容校验：source.spm、vocab.json、tokenizer_config.json、config.json 的 Git blob 哈希分别为 `3f695c68a3aeb685ded9a5db0865af02c986bebf`、`423d3deb0188828da557bb61494bf73e4b86d275`、`af90e7a4c0e5e8f828e146bdb499c22cef85740e`、`e2c7882d05248a3e47cfa69f3dc6d5cfd99a3c07`，与缓存目标名称一致；权重 SHA-256 为 `69a1d6ec829cee349360b3b677ac0aa99a7d88822d1a6578370029efffdca3f5`，也匹配缓存目标名称。此为本地缓存一致性，尚不是官方对象哈希核验。

2026-11-05：新增 `s1_pretrained_embedding_io.py`；io 上离线加载表并做冻结与下游梯度检查通过。该检查未接入 TreeHeap、真实训练数据或 checkpoint；缺少 sacremoses 的预处理一致性问题仍未解决。

io 任务 698：真实英文语料 128/16/16 文本窗口，三个模式各执行一步联合集成，冻结表无梯度，GPU checkpoint 重载 logits 最大误差为零。三模式连续共享同一个模型并非独立对照，3 步 loss 不是质量结果。训练合同、数据哈希、独立初始化、GPU 连续恢复及缺失预处理依赖仍待完成，不能据此启动正式任务。非模型摘要见 `../s1-echo/evidence/s1_pretrained_embedding_smoke/seed20261105/summary.json`。

io 任务 699：四组独立初始化共享非 embedding 参数，真实英文语料 512/64/64 文本，每组 10 步；三组预训练表冻结，随机对照可训练。非模型摘要见 `../s1-echo/evidence/s1_pretrained_matched_smoke/seed20261105/summary.json`；仅证明小规模接口可用，不能用于质量比较。任务 700 CPU/GPU 小线性模型续训测试通过，不能代替真实大模型端到端恢复；正式 runner、冻结预训练的真实续训核验、数据摘要和时间预算控制仍未完成。

重要边界：目前 `s1_pretrained_tree_model.py` 只是二叉线性 FOLD + 输出头，不含 TreeHeap 递归 QK/READ；不可未经说明用它作为完整 TreeHeap 长征或声称实现了统一架构。按时间单独运行各组也不保证相同步数；正式合同需要先做吞吐测量并固定一致的训练事件预算，同时处理总 72 小时与超时用户确认之间的约束。

架构候选核查：`../s3-generation/src/s3_tree_qk_path_encoding_smoke.py` 的 `TreeEncoder.embedding` 和 `TreeQKModel` 提供现成 embedding/FOLD/递归 QK 路线，`s3_tree_qk_stop_array.py` 是其适配器。需先核实 decoder 目标 token、padding 和原有训练合同，再设计 512 维冻结输入表到模型维度的投影接口；不能仅替换 embedding 而让预训练向量与线性层维度不匹配。是否采用该历史架构尚未验证。

任务 704：将该历史模型以固定八 token 窗口接入冻结预训练表、64 维投影和三种矩阵视角，真实英文语料每组仅一步，有限 loss 与输入表冻结检查通过。摘要 `../s3-generation/evidence/s3_pretrained_qk_real_smoke/seed20261106/summary.json`。此只证明接口，未覆盖四组完整预算、数据哈希、端到端 checkpoint、padding 长句、多种子或训练质量，正式长征仍未开始。
