# Lean Sequence Packing · 训练序列打包

用逐条执行的结果核对打包训练和批量解码，检查每个词元能看到哪些上下文。

[English](README.md) · [KV 缓存解码](#动态批次中的-kv-缓存解码) · [训练打包](#从主定理开始读) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/README.zh-CN.md)

> **两个请求换行时，最后一层的 KV 缓存漏换了。80 个 logit 有 40 个改变，10 次贪心选择却完全相同。**

修改动态批次调度器时，可以用这组 CPU Llama 记录检查每一层的键和值是否跟着请求移动。对照[正确交换](examples/kv/swap.json)和[故意漏换一层](examples/kv/stale.json)的记录，能定位到可见范围内第一个来自错误行的键。

安装仓库[指定的 Lean 工具链](lean-toolchain)和 Python 3.10+ 后，在仓库根目录离线运行，无需安装 PyTorch。

```sh
lake build Packing.KV
python3 -S scripts/kv.py examples/kv/swap.json

# 反例，预期退出码 1
python3 -S scripts/kv.py examples/kv/stale.json
```

[检查器](scripts/kv.py)对正确交换返回 0。漏换时返回 1，报告 `cache_history`，其中 `logit_changes` 为 40，`greedy_changes` 为 0。

第 1 帧第 0 行现在属于请求 1，但第 1 层槽位 1 的键首通道读到 −288，预期为 −863，单位为 10⁻⁴。检查这次交换时两层的 K 和 V 是否都执行了 `index_select`，下标应为 `[1, 0]`。

[Lean 内核](Packing/KV.lean)复验记录中的读址和网格上的缓存值与得分，假设采集与逐请求参考执行可靠。退出码 2 表示输入、证书或工具错误。

## 从主定理开始读

检查因果语言模型的打包批次与逐样本训练是否一致。Lean 4 核对注意力边界、预测目标和监督掩码，并根据累积窗口内的有效词元复查 DDP 损失和梯度归一化。

[复验命令与证明](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-seq-packing)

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

## 两类跨样本错误

即使位置编号已经重置，全局下三角注意力仍会读到前一个样本。即使注意力已隔离，损失也可能跨越样本边界。检查器分别核验这两处。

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

### 核对实测损失和梯度

[反向钩子故障记录](examples/measured/bad-backward.json)和[正确记录](examples/measured/ddp.json)的窗口元数据完全相同，前向损失均为 **4 比特**。PyTorch 钩子将梯度减半，最大绝对误差为 **0.09921875**。首个差异出现在微批次 0 的坐标 17，实测为 0.025，模型计算得 0.05。普通窗口命令只核对调度、掩码及缩放元数据，核对数值时使用实测模式。

```sh
lake build
.lake/build/bin/window --measured examples/measured/ddp.json
.lake/build/bin/window --emit-lean --measured examples/measured/ddp.json > /tmp/Measured.lean
python3 scripts/verify_window.py --measured --certificate /tmp/Measured.lean examples/measured/ddp.json
# 只有梯度错误，预期退出码 1
.lake/build/bin/window --measured examples/measured/bad-backward.json
```

[验证脚本](scripts/verify_window.py)也支持普通窗口或 `--sft BATCH.json WINDOW.json`。脚本给输入文件做快照，用本地构建重新生成证明，再让 Lean 复验新生成的文件。指定 `--certificate FILE` 时，先逐字节比较外部证书和新生成的文件。即使只给任一 JSON 加一个换行，原证书也会以退出码 1 和 `certificate_mismatch` 被拒绝。证明文件用十六进制注释保存原始字节，在定理中保存类型化数据。脚本只让 Lean 运行本地可信生成器的输出。配对检查在内核外完成，绑定所给记录，不鉴定采集来源。

实测记录必须有两个对象，`window` 格式同上，`probe` 有以下观测字段。

| 字段 | CPU 采集内容 |
| --- | --- |
| `weight_bits` | 8×8 的 float64 嵌入表按行排列的 64 个指数，logit 等于负指数乘 ln(2)。每行概率为 [64,32,16,8,4,2,1,1]/128，按输入 ID 循环左移。ID 范围为 0–7。 |
| `locals` | 按调度顺序每个微批次一项。`input_ids` 和未移位的 `labels` 来自打包张量。`values` 包含缩放后的局部损失和钩子在累积前观测的 64 个参数梯度。`after_backward` 保存反向传播后的 64 个累积梯度，最后一步已同步。 |
| `single`、`ranks` | 独立单机向量和每个 Gloo rank 按序记录的 `{rank, values}`。向量依次为全局平均损失及全部同步梯度。跳过整窗时，包括局部钩子值在内的所有结果向量均为空。 |

坐标 0 是换算成比特的交叉熵，坐标 1–64 是原自然对数损失的梯度，按行排列。所有输出均按 10⁻¹² 为单位取最近整数。检查器对精确整数交叉相乘，因此局部及全局均值必须能用这个精度精确表示。例如无法精确表示的三分之一会被拒绝。[`measured_mean`](Packing/Measured.lean) 从局部评分计算与观测的规约推出每个实测坐标的结果。[`source_mean`](Packing/Measured.lean) 进一步证明直接查看每条原始样本内的相邻 token 对可得相同均值，参考计算无需移位标签或 rank 编号。

模型采用分母为 2 的幂的概率、以 2 为底的负对数损失和 softmax 减去独热向量的梯度公式。浮点计算、定点转换、钩子来源和框架实现仍属信任边界。证书只验证该模型下记录的定点数值，不保证任意 Llama 权重或内核的数值结果。

使用下文的 Python 环境执行 `PYTHON=.venv/bin/python ./scripts/check.sh --framework`，会运行[双进程 Gloo 采集](scripts/capture_ddp.py)，逐字节比对 4 条元数据和 5 条实测记录。采集时也将未转为定点数的 float64 平均损失和每个梯度与独立的逐对参考计算比较，绝对和相对容差均为 1e−12。[微批次均值反例](examples/measured/local-mean.json)要求损失绝对误差和最大梯度绝对误差均大于 1e−3。[离线回归](tests/measured.py)独立重建相邻 token 对的评分并修改每个坐标，也覆盖所有 rank 与参考值同时出错、彼此仍然相等的情况。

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

## 动态批次中的 KV 缓存解码

两层 CPU Llama 先对两条不同长度的提示词做预填充，再交换两行，每条请求追加两个 token。最后一次调用仅保留较长的请求。短请求在逻辑位置 2 读取第一个键时，左侧有一个填充槽，所以最早的键在物理槽位 1。

| CPU 实测记录 | 整数网格上的结果 |
| --- | --- |
| [交换两行](examples/kv/swap.json) | 10 次查询均与逐请求无缓存执行一致。三次快照共观察到 352 个 K/V 标量。 |
| [另一种调度](examples/kv/compact.json) | 8 次查询均一致。保留的 6 个 token 所在请求改变了同批样本、填充量、请求编号和切块边界。 |
| [漏换一层](examples/kv/stale.json) | 读到了另一行的历史缓存。预填充之后的 logit 全部改变。 |
| [掩码缺口](examples/kv/hole.json) | 第 0 层应读取槽位 [0, 1, 2, 3]，实际只读了 [0, 2, 3]，22 个 logit 改变。 |
| [默认位置](examples/kv/positions.json) | 有左填充的请求从旋转位置 1 开始。80 个 logit 全部相同，仍违反逻辑位置从 0 开始的约定。 |
| [相同提示词](examples/kv/equal.json) | 两条请求的身份不同。两层的键和值都按 `[1, 0]` 交换。 |
| [漏调重排](examples/kv/skipped.json) | 最后一层未执行选择。96 个缓存标量与 32 个 logit 都和相同提示词正例一致。 |
| [选错父行](examples/kv/wrong.json) | 调用方仍要求按 `[1, 0]` 交换，最后一层实际选择 `[0, 1]`。所有测量值均相同。 |

重排错误和掩码缺口由采集脚本注入。位置案例使用模型默认值。在这组输入上，位置偏移可以保留全部得分。这些案例检验调用方与模型之间的约定。

### 复验缓存证据

安装仓库固定版本的 Lean 工具链及 Python 3.10+ 后，以下命令可离线运行。

```sh
lake build
out=$(mktemp -d)
python3 -S scripts/kv.py examples/kv/swap.json --write "$out/Swap.lean"
python3 -S scripts/kv.py examples/kv/swap.json --verify "$out/Swap.lean"
python3 -S scripts/kv.py examples/kv/compact.json
python3 -S scripts/kv.py examples/kv/equal.json
# 以下各次签发和核验均应返回 1，表示内核已复验拒绝结论。
for name in stale skipped wrong; do
    for mode in --write --verify; do
        status=0
        python3 -S scripts/kv.py "examples/kv/$name.json" "$mode" "$out/$name.lean" || status=$?
        test "$status" -eq 1 || exit 1
    done
done
```

[命令行工具](scripts/kv.py)输出 JSON。通过（退出码 0）与拒绝（退出码 1）都用 Lean 的 `--trust=0` 复验。退出码 2 包括格式错误、证书不匹配、工具和读写故障。请把证书写到新路径。核验时先逐字节比较提交的证书和重新生成的源码，仅编译新生成的源码。证书中的 SHA-256 注释绑定原始 JSON 字节。移动文件不影响核验，追加换行需要重新签发。内核检查有类型的记录，适配器和字节比对属于可信部分。

[Lean 库](Packing/KV.lean)从相邻两帧的请求顺序重建所需行号。`routed` 核对各层完整的操作记录，包括预填充时的空记录。`origins` 证明后续每一帧中，各层的键和值都选中了上一帧中确实存在、属于同一请求的父行。保留的历史前缀与该父行的完整缓存一致，包含填充槽。若历史值出现差异，仍优先报告 `cache_history`。若测量值相同但操作错误，则报告 `layer_gather`。

`snapshot` 归纳重建每次去掉左填充的缓存前缀。`decode_equivalence` 使用实际观测到的下标读取物理快照，证明每条请求的完整事件流等于独立全序列执行。`read_at` 在任意层和因果位置恢复键值，排除未来读。`reschedule` 适用于交换与缩批两组记录共同保留的请求。若独立参考记录采用贪心续写，`greedy_decode` 还证明缓存路径每个续写 token 都由前一个得分向量选出，覆盖跨块边界。指定续写内容的记录即使 `greedy_reference=false` 也可以通过一般缓存检查。

八份证书都证明测量计数。历史值、掩码和位置三组故障各自证明某条请求的事件流确实不同。对于相同提示词的两个故障，内核同时证明事件流相同（`sameEvents`）与重排错误（`notRouted`）。[离线对照](tests/kv_controls.lean.in)分别反证两者的 `Origins`，证明除重排记录外的所有字段都相同，还单独检验了换入同一块的未来键的情形。

### 记录格式与边界

- 顶层字段为 `layers`、`headDim`、`vocab`、`requests` 和 `frames`。每条独立请求给出正的提示词长度 `prompt` 以及有序的 `steps`。每一步包含输入 `token`、`kv` 单元和完整的 `logits` 向量。一个单元按层列出 `{key, value}`，两个向量长度均为 `headDim`。K/V 通道和 logit 以 10⁻⁴ 为单位，记录为有符号 int32。
- 每帧包含新增物理列数 `width` 和按物理行排列的 `rows`。每行记录从 0 开始的请求编号 `request`、调用方指定的上一帧行号 `parent`（预填充时为 null）、包含填充槽位的完整更新后缓存 `cache`，以及真实的 `queries`。首帧将每条提示词左填充到同一宽度。后续每帧的活跃请求都前进该帧的完整宽度，完成后必须退出批次。
- 每帧必须按层提供 `gathers`。`key` 和 `value` 分别列出对应张量在批次维度的每次 `index_select` 调用。两行交换一次记为 `[[1,0]]`，按原序选择一次记为 `[[0,1]]`，没有调用记为 `[]`。该模型要求预填充时不调用，之后每帧每个张量恰好调用一次，原序选择也要记录。缺少实测操作的旧文件需重新采集。
- 每次查询记录 `token`、从 0 开始的旋转位置 `position`、物理槽位 `slot`、各层按顺序可见的完整物理下标 `reads` 和 `logits`。交换行后，短提示词的第 2 号位置能看到槽位 1–3。槽位 0 是填充，槽位 4 是同一块中的未来 token。
- 适配器接受不超过 256 KiB 的 UTF-8 JSON，最多有 8,192 个有类型的值（含容器）。每个列表至多 64 项，非测量整数范围为 0–64。字段名必须精确，数值只接受整数字面量。未知字段、重复字段、浮点数和布尔值都会被拒绝。

沿用上面的 CPU 环境，用 torch 2.8.0+cpu 和 transformers 4.57.3 [重新采集](scripts/capture_kv.py)。

```sh
out=$(mktemp -d)
.venv/bin/python scripts/capture_kv.py --out "$out/cpu"
diff -r examples/kv "$out/cpu"
PYTHON=.venv/bin/python ./scripts/check.sh --framework
```

脚本先无缓存地逐步贪心生成续写，再逐请求独立跑一次完整序列。随后将同样的 token 分块送入 Transformers `DynamicCache`。在每次重排期间，`TorchDispatchMode` 按张量对象身份记录 `aten.index_select` 实际使用的下标。采集器核实返回的 K 和 V 对象确实装入原缓存层，拒绝不支持的张量替换和重排期间的原地操作。采集钩子检查旋转位置、缓存位置、RoPE 之后的键、值和 eager 注意力的加法掩码，并核对可见下标与取整前后的 argmax。

[扩展 CPU 测试](tests/framework_kv.py)运行 16 种调度、213 次查询，包括对四条相同提示词的重排。测试还在保持调用方计划不变的条件下改动底层执行。只对值张量漏调、错选或重复选择，检查器都能拒绝。若丢弃选中的张量，采集器会报错。

证明假设采集真实、请求身份可信、独立参考记录可靠，比较共同整数网格上的值与因果可见性。采集使用一个 KV 头，所有查询头共享相同的可见下标。操作观测覆盖固定版本的 CPU eager 重排路径。范围之外包括模型浮点运算、舍入、采集真实性、GPU 内核、分页、滑动窗口、束搜索分支及运行中新增请求。
