# Lean Sequence Packing · 训练序列打包

[English](README.md) · [Lean 项目目录](https://github.com/shencebebetterme/lean-portfolio/blob/main/README.zh-CN.md)

把多个样本拼成一条长序列后，每个位置能看到的 token 和该预测的目标，还与逐样本训练一致吗？这个 Lean 4 项目为一种无填充的因果语言模型训练配置证明了这项性质，并提供了检查真实训练数据记录的命令行工具。

即使位置编号已经重置，全局下三角注意力仍会读到前一个样本。即使注意力已隔离，损失也可能跨越样本边界。检查器分别核验这两处。

## 用 TRL 和 Llama 检查选择性监督

[实采批次](examples/sft/trl.json)里，TRL 把 5 条样本重排为 3 个最多含 8 个 token 的分组。17 个位置里只有 **7 个有效预测**。提示词本身的标签虽然被忽略，仍可为预测提供上下文。当前 logit 的监督由**下一 token** 决定，要求它属于同一样本，并同时通过回答掩码和助手掩码。

```sh
lake exe packing --sft examples/sft/trl.json
lake exe packing --sft examples/sft/chat.json
lake exe window --sft examples/sft/llama-batch.json examples/sft/llama-window.json
# 预期退出码 1，查询 6 能读到上一条样本
lake exe packing --sft examples/sft/all-ones.json
```

[全 1 掩码反例](examples/sft/all-ones.json)只多传入一个二维注意力掩码。固定版本的 CPU Llama 中，位置和标签仍然正确，21 个参数张量的梯度却全部发生了变化。[位置推导证明](Packing/SFT/Positions.lean)解释了模型在不传该掩码时如何恢复样本编号。

[联合证明](Packing/SFT/Distributed.lean)追踪每一个有效预测从打包、分配给 rank 到全局归一化的过程。对事件的任意精确有理数评分，它证明最终结果等于按原始样本独立计算的有效 token 均值。详见 [SFT 指南](docs/SFT.zh-CN.md)，包含 JSON 接口、8 个实际执行的反例、内核回放、双进程 CPU 实验和可选的 `./scripts/check.sh --sft` 测试。

## 梯度累积与 DDP 全局归一化

独立的 [window 检查器](Window.lean)逐窗口核对梯度累积，支持打包后的提示词和回答掩码，以及最后不足一个窗口的情况。[双进程 CPU 记录](examples/ddp.json)中，四个微批次的有效目标数分别为 **3、0、1、1**。DDP 会对两个 rank 的梯度求平均，因此每个微批次的损失总和都应乘以 **2/5**。如果先对每个微批次求均值再平均，第一个微批次的系数就会变成 2/12，损失和梯度都会改变。

```sh
lake exe window examples/ddp.json
lake exe window examples/empty.json
lake exe window examples/tail.json
lake exe window --emit-lean examples/ddp.json > /tmp/WindowReplay.lean
lake env lean /tmp/WindowReplay.lean
# 预期退出码 1，微批次 0 的分母实际为 12，应为 5
lake exe window examples/local-mean.json
```

命令读取单个 JSON 文件。退出码 0 表示通过，1 表示语义不符，2 表示输入、用法、读写错误或超出证书限制。默认向标准输出写 JSON。证书模式成功时输出 Lean 源码，失败时向标准错误写诊断。仅使用最多 20 位的普通整数，文件上限 16 MiB。生成证书时最多支持 16 个微批次、64 个样本和 64 个 token。

- `world` 和 `accumulation` 均为正数。`start` 是从零开始、按累积步数对齐且小于 `total` 的数据加载步。窗口长度为 `min(accumulation, total - start)`。先按步、再按 rank 排序，每一步的每个 rank 恰好一个微批次。
- `batches` 的每个微批次包含一组打包样本。每个样本是一串 `[token_id, completion]`。独立参考计算只预测同一样本内且回答标志为真的后继 token。每个样本的首 token 都不参与预测。空批次和全部忽略的 rank 贡献为零。
- `micros` 记录 `step`、`rank`、与 logit 对齐的 `targets`（忽略值为 −100）、有效数量 `count`、损失缩放分子 `numerator` 和分母 `denominator`，以及反向传播同步标志 `sync`。当 `global_count` 为正时，分子分母必须原样记录为 (world, global_count)，所有 rank 包括空 rank 仅在最后一步同步。[整窗为空](examples/empty.json)时要求 (0, 1)、不同步且 `update=false`。[最后一个窗口](examples/tail.json)仅有一步。

[`normalized` 定理](Packing/Accumulation.lean)允许为每个步、rank、logit 和目标指定任意有理数贡献，证明分布式结果等于所有有效 token 的均值。贡献可取损失或任意梯度坐标，空窗口两边均返回 `none`。生成的证书由 Lean 内核计算核验输入值。证明假设逐 token 贡献相同、累积期间参数固定、梯度线性相加且 DDP 标准求平均。信任源数据、窗口边界、采集过程、JSON 解析和框架执行。此模型不覆盖浮点误差、自动微分正确性、注意力隔离、自定义规约、裁剪或优化器更新。使用上面的 SFT 联合模式还可核对源 token、掩码交集和注意力。

使用下文的 Python 环境执行 `PYTHON=.venv/bin/python ./scripts/check.sh --framework`，会运行 [PyTorch Gloo 采集](scripts/capture_ddp.py)并逐字节比对四条记录。脚本使用 float64 嵌入模型、求和交叉熵和 DDP `no_sync`，对照独立单机均值的损失和全部梯度元素，绝对和相对容差均为 1e−12。[错误缩放实验](examples/local-mean.json)要求损失绝对误差与最大梯度绝对误差都大于 1e−3。

## 查看完整监督的实采记录

项目[固定工具链](lean-toolchain)为 Lean 4.35.0。默认测试还需要 Bash 和 Python 3.10 以上版本，只用 Python 标准库。

```sh
lake exe packing examples/transformers.json
./scripts/check.sh
```

[框架采集记录](examples/transformers.json)含 3 个样本、6 个 token 和 3 个有效预测。累计长度为 `[0,3,4,6]`，相邻两项确定一个左闭右开的区间。

| 查询下标 | 样本 | 输入 ID | 样本内位置 | 可见键下标 | 移位前标签 | 当前 logit 的目标 |
|---:|---:|---:|---:|:---|---:|---:|
| 0 | 0 | 11 | 0 | 0 | −100 | 12 |
| 1 | 0 | 12 | 1 | 0, 1 | 12 | 13 |
| 2 | 0 | 13 | 2 | 0, 1, 2 | 13 | −100 |
| 3 | 1 | 21 | 0 | 3 | −100 | −100 |
| 4 | 2 | 31 | 0 | 4 | −100 | 32 |
| 5 | 2 | 32 | 1 | 4, 5 | 32 | −100 |

把每个样本的首个标签设成 `-100`。整体左移一次后，后续样本的首个掩码恰好落在**前一个样本的末尾预测**上。在标签右端补一个忽略值，还能覆盖整批的最后一个预测。下标 3 所在样本的长度为 1，因此没有有效预测。若所有样本长度都为 1，结构检查仍通过，报告中 `empty_loss` 为 `true`。此时应跳过按有效 token 求平均的操作，以免分母为零。

下面三条命令可以分别运行，预期退出码均为 1。

```sh
lake exe packing examples/leaky-attention.json
lake exe packing examples/unmasked-boundary.json
lake exe packing examples/unshifted-loss.json
```

- [注意力越界](examples/leaky-attention.json)中的位置编号完全正确，但查询 3 能看到前一条样本的键 0–2。
- [遗漏边界掩码](examples/unmasked-boundary.json)中的原始标签和移位结果彼此一致，但下标 2 的预测目标变成了下一条样本的 token 21。
- [未移位损失](examples/unshifted-loss.json)把原始标签直接交给损失函数。正确的第一个目标应是 12。

## 从主定理开始读

[`packing_equivalence`](Packing/Equivalence.lean) 比较两个完整、有序的事件列表。每个事件包含样本内位置、按键顺序排列的可见 token、目标或忽略值。两侧都保留被忽略的事件。

```lean
theorem packing_equivalence (h : check rows t = true) :
    packedEvents t = (rows.map independentEvents).flatten
```

| 文件 | 证明内容 |
|:---|:---|
| [Layout](Packing/Layout.lean) | `cu_step` 给出每段的起止坐标，`partition` 证明每个 token 恰好属于一个区间，`flatten_token` 恢复源 token。 |
| [Attention](Packing/Attention.lean) | `owner_at` 和 `position_at` 恢复源样本与局部位置，`visible_iff_attends` 证明连续可见区间与累计长度定义的掩码一致，`attends_iff_local` 保留且仅保留样本内因果边。 |
| [Loss](Packing/Loss.lean) | `shift_packed` 证明全局移位与逐样本构造目标相同，`boundary_iff` 刻画哪些预测被忽略，`no_cross_sample_target` 给出每个有效目标来自同一条样本的证据。 |
| [Check](Packing/Check.lean) | `check_iff` 连接可执行检查器、输入约束和规范记录。`checked_cuts`、`checked_maximum`、`checked_local`、`checked_labels` 与 `checked_loss_edge` 把结论落实到实际通过检查的记录。 |
| [Equivalence](Packing/Equivalence.lean) | `sample_noninterference` 允许改变其他样本或移动保留样本，后者的事件不变。`fold_equivalence` 适用于按固定顺序处理事件的任意确定性左折叠。 |
| [反例](tests/Counterexamples.lean) | 内核检查的反例覆盖上面的错误、错误合并分段、空样本和全部为单 token 的批次。 |

对于小记录，可以让 Lean 直接回放**观测到的值**。导出的文件用 `by decide` 核验具体观测，再应用通用等价定理。

```sh
lake exe packing --emit-lean examples/transformers.json > /tmp/PackingReplay.lean
lake env lean /tmp/PackingReplay.lean
```

## 完整监督的记录格式和适用范围

原始样本是核验依据之一。即使拼接结果的 token 完全相同，只要分段与原始样本不一致，检查就会失败。请独立保留原始样本，避免从待检查的分段反推输入。

| JSON 字段 | 约定 |
|:---|:---|
| `samples` | 非空样本列表，每条样本都是非空 token ID 列表。总长度 `T ≤ 2³¹−1`。每个 ID 是有符号 int64 可表示的非负整数。零也被视作真实 token。 |
| `batch.input_ids`、`batch.labels`、`batch.position_ids` | 形状为 `[1,T]` 的整数数组，采集时为 int64。完整的下一 token 监督，位置从 0 开始，分隔标签为 `-100`。 |
| `batch.seq_idx` | 每个 token 所属的样本编号，从 0 开始，形状 `[1,T]`，类型 int32。 |
| `batch.cu_seq_lens_q`、`batch.cu_seq_lens_k` | 两个相等的 int32 向量，若有 `B` 个样本，长度为 `B+1`。起点为 0，严格递增，终点为 `T`。 |
| `batch.max_length_q`、`batch.max_length_k` | 样本长度的精确最大值。 |
| `trace.causal`、`trace.first_key` | 前者为 `true`，后者是长度 `T` 的向量。查询 `q` 的可见键恰好落在闭区间 `[first_key[q], q]`。 |
| `trace.shifted_labels` | 损失函数处观测到的目标，与各个 logit 对齐，向量长度 `T`。 |

`batch` 采用 [Transformers 拼接整理器](https://huggingface.co/docs/transformers/en/main_classes/data_collator#transformers.DataCollatorWithFlattening)启用可选元数据后的格式。`samples` 和 `trace` 是本项目的采集字段。累计长度对应 [FlashAttention 变长接口](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py#L1321-L1372)的 `cu_seqlens_q/k` 约定，采用等长 Q/K、无限上下文的因果自注意力。

证明从有类型的 Lean 数据开始。JSON 转换、采集来源是否可信、原始张量类型和实际运行的内核都在证明范围之外。记录首个可见键之前，必须先验证可见区间连续，单独记录最小下标无法表达中间缺失的键。完整监督模式未覆盖填充、自定义提示词掩码、预先移位的标签、滑动窗口、Q/K 长度不等的情形，也未证明 GPU 执行、数值舍入、随机层、模型权重或优化器更新。

## 命令行和本地验证

```sh
lake exe packing --plan examples/samples.json
.lake/build/bin/packing --plan examples/samples.json | .lake/build/bin/packing
```

`--plan` 从只含 `samples` 的文件生成参考记录。核验时可传入一个 JSON 文件，或从标准输入逐行读取单行 JSON。工具拒绝未知或重复字段，整数只用十进制字面量，最多 20 位。每条记录上限为 16 MiB，可导出证明的记录上限为 64 个 token。退出码 0 表示成功，1 表示语义不符，2 表示输入格式、用法或读写错误。多条记录取最高退出码。诊断下标沿拼接后的向量从 0 计数。

[默认测试](scripts/check.sh)构建全部模块，审计定理依赖，运行 `leanchecker`，回放具体证明并确认篡改后无法通过。[独立 Python 对照程序](tests/check.py)枚举总长度 1 到 9 的 511 种正长度有序分段，逐一修改 11 个字段，检查 5,621 次拒绝结果，并覆盖畸形输入、形状和整数边界。装好 Lean 工具链后，默认测试可离线运行。

### 可选的 CPU 复现

以下安装命令在 Linux 和 Python 3.13 下验证过。采集不需要预训练模型、GPU 或外部数据集。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
.venv/bin/python -m pip install --only-binary=:all: 'transformers==4.57.3'
PYTHON=.venv/bin/python ./scripts/check.sh --framework
```

[采集脚本](scripts/capture.py)执行[固定版本的整理器](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/data/data_collator.py#L1878-L1962)，按同一样本和下三角关系构造掩码，使用全零分数与单位矩阵值向量探测 [PyTorch CPU SDPA](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html)，核验每个查询实际可见的区间。脚本还记录 [`ForCausalLMLoss`](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/loss/loss_utils.py#L42-L64) 传给[交叉熵](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.cross_entropy.html)的目标张量。

可选测试逐字节比较采集记录，对总长度不超过 7 的 127 种分段进行核验，并在明确的误差容限内比较打包与逐样本的前向输出和梯度。若全部目标均被忽略，测试确认实际平均损失为 NaN，并跳过损失梯度比较。CPU 探测器只处理最多 128 个 token，且 ID 介于 0 和 4095 之间。
