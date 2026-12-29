# 从 TRL 打包到 DDP 的选择性监督

[English](SFT.md) · [项目概览](../README.zh-CN.md) · [Lean API](../Packing/SFT.lean)

应该让哪个 logit 学习回答的第一个词？[源样本 0](../examples/sft/source.json) 的提示词以 token 8 结尾，回答从 token 4 开始。8 本身的标签被忽略，但**位置 1 的 logit** 仍应预测 4。

| 样本内位置 | Token | 回答掩码 | 助手掩码 | 原始标签 | 当前 logit 的目标 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 0 | 0 | −100 | −100 |
| 1 | 8 | 0 | 1 | −100 | 4 |
| 2 | 4 | 1 | 1 | 4 | −100 |

位置 `p` 有效，当且仅当同一样本内存在 `p+1`，且 `p+1` 的两个掩码均为 1。提示词里也可能有以前的助手回答。[对话记录](../examples/sft/chat.json)第 0 条样本位置 4 的历史回答满足助手掩码，却不属于本次回答。3 条新回答一共只有 4 个 token 计入损失。

## 运行实采记录

安装 Lean 4.35.0 后，在仓库根目录运行下面的命令。核验仓库内的记录不需要 Python 依赖。

```sh
lake build
.lake/build/bin/packing --sft examples/sft/trl.json
.lake/build/bin/packing --sft examples/sft/chat.json
.lake/build/bin/packing --sft examples/sft/singletons.json
.lake/build/bin/packing --plan-sft examples/sft/source.json | .lake/build/bin/packing --sft
.lake/build/bin/window --sft examples/sft/llama-batch.json examples/sft/llama-window.json
```

[TRL 记录](../examples/sft/trl.json)的分组为 `[[1,4],[3,0],[2]]`。按实际执行顺序，分段边界是 `[0,6,8,13,16,17]`，每组有效预测数为 `[4,3,0]`。总损失应除以 **7**。没有有效目标的一组贡献为零。若[整窗目标全部忽略](../examples/sft/all-ignored.json)，本项目的策略是跳过反向传播。CPU 实验显示，直接让模型求均值会得到 NaN。

规划器根据**给定的分组及顺序**计算参考记录。审计时，应独立保留源样本并观测实际批次及损失函数输入。单独一份规划结果无法说明模型实际执行了什么。

### JSON 约定

| 必需字段 | 含义 |
|:---|:---|
| `samples` | 按原始顺序排列的非空样本列表。每条样本都含 `input_ids`、`completion_mask`、`assistant_masks` 三个等长非空向量。Token ID 为有符号 int64 可表示的非负整数，0 也是真实 token。掩码只用整数 0 和 1，未启用的掩码用全 1 表示。 |
| `bins` | 按实际消费顺序排列的非空分组。组内为从 0 开始的源样本下标，即使内容相同，每个下标也必须恰好出现一次。 |
| `max_length` | 每个分组的 token 容量，必须为正。总长度 `T` 与容量均需在有符号 int32 范围内。整理器可将多个组拼成超过单组容量的一个批次。 |
| `batch` | 实际 `input_ids`、`position_ids` 和未移位 `labels`，形状均为 `[1,T]`。每条样本的位置从 0 开始，首标签为 `-100`。 |
| `trace.first_key` | 对每个查询 `q`，所有层和所有头的可见键必须恰好是闭区间 `[first_key[q],q]`。向量长度为 `T`，全局下标从 0 计数。 |
| `trace.shifted_labels` | 在交叉熵入口观测的目标，长度 `T`，与 logit 对齐，忽略值为 `-100`。 |
| `trace.num_items_in_batch`、`trace.skip_backward` | 整个窗口的有效预测数，以及是否跳过反向传播的布尔值。 |

`--plan-sft` 只接收表中前三个字段。`--sft` 和 `--plan-sft` 均可读取一个 JSON 文件，或从标准输入逐行读取紧凑 JSON。每条记录上限 16 MiB，整数字面量最多 20 位。未知和重复字段均被拒绝。退出码 0 表示通过，1 表示检查不符，2 表示格式、读写、用法或证书大小错误。向量诊断会尽可能给出展平下标、源样本、分组和局部位置。

### 对照反例

以下每条记录都在固定版本中主动改变一个条件后重新执行并采集。对每条记录运行 `lake exe packing --sft examples/sft/NAME.json`，预期退出码为 1。

| 记录 | 改动 | 检查发现 |
|:---|:---|:---|
| [all-ones](../examples/sft/all-ones.json) | 给 Llama 传入二维全 1 注意力掩码 | 查询 6 从键 0 开始读取，正确起点是 6。参考执行中 21 个参数张量的梯度全部改变。 |
| [missing-lengths](../examples/sft/missing-lengths.json) | 整理器缺少 `seq_lengths` | 样本 4 的起始位置错误地变成 6。 |
| [missed-boundary](../examples/sft/missed-boundary.json) | 恢复样本首位原始标签 | Logit 5 学到了另一条样本的 token 6。 |
| [prompt-leak](../examples/sft/prompt-leak.json) | 关闭只监督回答的选项 | 下标 9 开始监督提示词。 |
| [missing-assistant](../examples/sft/missing-assistant.json) | 丢失助手掩码 | 下标 3 开始监督本应排除的 token。 |
| [mask-offset](../examples/sft/mask-offset.json) | 把已移位的掩码交给处理原始标签的整理器 | 下标 5 丢失标签 9。 |
| [dense-count](../examples/sft/dense-count.json) | 按 `T − 样本数` 归一化 | 损失和梯度都变为正确值的 7/12。 |
| [truncated](../examples/sft/truncated.json) | 将分组容量限制为 5 | TRL 截短了含 6 个 token 的源样本 1，检查器拒绝该记录。 |

## 从检查器读到证明

导入 `Packing.SFT`。[共享解码器](../Packing/SFT/Json.lean)的类型是 `Packing.SFT.decode : String → Except String (Packing.SFT.Source × Packing.SFT.Trace)`。解析只检查结构，还需对两个返回值应用 `Packing.SFT.check`。

```lean
theorem packing_equivalence (h : check src t = true) :
    packedEvents t = (src.ordered.map sampleEvents).flatten

theorem checked_count (h : check src t = true) :
    t.numItems = (packedEvents t).countP active

theorem distributed_equivalence (score : Event → Rat) (h : checkWindow src t w o = true) :
    Accumulation.distributed w o (contribution src t w score) =
      independentMean score src.samples
```

1. [Source](../Packing/SFT/Source.lean) 按下标证明精确出现次数与来源。`covers_eq_sorted` 证明排序检查与置换判定等价。无需假设 BFD 分组最优。
2. [Positions](../Packing/SFT/Positions.lean) 证明带有符号重置量的累加恢复观测位置。统计相邻位置之差不等于 1 的次数即可恢复样本序号，连续多个单 token 样本也成立。`checked_visible_iff_inferred` 证明由此推导的因果掩码与记录中的可见区间对任意查询、键都等价。
3. [Labels](../Packing/SFT/Labels.lean) 和 [Equivalence](../Packing/SFT/Equivalence.lean) 证明屏蔽样本首标签后整体移位等于独立逐样本取目标。`Packing.Event` 包含局部位置、完整可见前缀和目标。被忽略的位置也会保留。`event_permutation` 联系打包记录与原始样本顺序，[Compatibility](../Packing/SFT/Compatibility.lean) 给出样本互不干扰以及恢复完整监督的条件。
4. [Objective](../Packing/SFT/Objective.lean) 证明原始标签、移位目标、源样本事件和逐组计数给出相同分母。`accumulation_equivalence` 让各组使用同一个全局分母。精确有理数求和不受样本重排影响。
5. [Window](../Packing/SFT/Window.lean) 将每组对应到某一步某个 rank 的一个微批次，先按步再按 rank 排列。联合检查覆盖所有 token ID 和两种掩码的交集，包括被忽略的上下文。[Distributed](../Packing/SFT/Distributed.lean) 用组号 `world × (step − start) + rank` 恢复全局 logit。`distributed_terms` 证明规约前各项顺序一致，`distributed_equivalence` 证明最终结果等于按源样本独立计算的有效 token 均值。

小记录可导出包含观测值的证书，以 `by decide` 证明检查通过。上限是 64 个 token，联合证书另限 16 个微批次。

```sh
lake exe packing --emit-sft-lean examples/sft/trl.json > /tmp/SFTReplay.lean
lake env lean /tmp/SFTReplay.lean
lake exe window --emit-lean --sft examples/sft/llama-batch.json examples/sft/llama-window.json > /tmp/Joined.lean
lake env lean /tmp/Joined.lean
```

## 复现 CPU 实验

以下配置在 Linux 和 Python 3.13 上验证过。这个可选测试包含原有 `--framework` 套件。[依赖文件](../requirements-sft.txt)固定了框架版本。安装后只使用合成数据、本地分词器和随机初始化权重。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
.venv/bin/python -m pip install --only-binary=:all: -r requirements-sft.txt
PYTHON=.venv/bin/python ./scripts/check.sh --sft
.venv/bin/python scripts/capture_sft.py --source examples/sft/source.json | .lake/build/bin/packing --sft
```

- [采集器](../scripts/capture_sft.py)提供 `capture(samples, max_length)`。TRL 0.26.2 的 [BFD 打包器](https://github.com/huggingface/trl/blob/v0.26.2/trl/data_utils.py#L645-L697)随 token 一并移动来源标记，[无填充整理器](https://github.com/huggingface/trl/blob/v0.26.2/trl/trainer/sft_trainer.py#L159-L250)读取实际的 `seq_lengths`。[对话输入](../examples/sft/conversations.json)还会使用本地生成模板执行 [SFTTrainer](https://github.com/huggingface/trl/blob/v0.26.2/trl/trainer/sft_trainer.py#L898-L1103)。带标记的第二次打包必须精确复现它生成的数据集。
- Transformers 4.57.3 的 [Llama](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py#L350-L408) 使用 eager 模式，关闭缓存和 dropout，不显式传入注意力掩码。[打包位置检测](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py#L637-L661)只在[特定条件](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py#L734-L742)下执行。采集器逐层逐头核对两层各四个头的 softmax 概率，要求数值有限且正值区间连续。它还观测 [Trainer 的计数](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/trainer.py#L5595-L5659)，截取 [ForCausalLMLoss](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/loss/loss_utils.py#L28-L64) 真正传入交叉熵的目标。
- [CPU 对照](../tests/framework_sft.py)运行 28 个有效批次和 8 个反例。对 26 个具有有效预测的批次，先比较打包与独立逐样本的 logits，再对比打包、逐样本和逐组累积的平均损失与全部 21 个参数梯度。绝对容差 3e−6，相对容差 3e−5。参考运行的最大绝对误差向上取整后，logits 为 5.97e−8，损失为 4.77e−7，梯度为 1.20e−7。
- [两个 Gloo 进程](../tests/ddp_sft.py)直接运行 PyTorch [DDP](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html)，第一步使用 `no_sync`。[批次](../examples/sft/llama-batch.json)和[窗口](../examples/sft/llama-window.json)共有 25 个 token，有效目标数为 `[2,4,3,0]`，局部缩放系数为 `2/9`。每个 rank 将同步后的全部梯度与新建同权重模型独立逐样本计算的结果对照，实测最大梯度误差低于 3.36e−8。
- 仅依赖标准库的[离线测试](../tests/sft.py)核验 2,532 个掩码与分组组合，拒绝 17,724 次字段修改。它还检查不足完整步数的尾窗、跳过更新，以及修改提示词但保持所有目标不变的反例。该反例能单独通过窗口检查，联合检查则会失败。

### 可信边界

Lean 证明始于有类型的观测记录。它假设源掩码、来源标记、批次、损失函数输入、同步和连续因果可见区间均被如实采集。代码核验给定分组，未形式化上游分组算法、对话模板、JSON 解析器和张量执行。CPU 实验最多支持 512 个 token，ID 范围为 0–63。TRL 会对其支持的 FlashAttention 实现以外的无填充训练发出警告。本实验直接检查固定版本的 eager CPU 路径，结论不推广至其他版本、内核或注意力模式。

精确目标函数假设参数固定，同一事件的确定性贡献相同。在线性累积和 DDP 标准平均条件下，贡献可表示损失或一个梯度坐标。证明范围不含浮点误差、自动微分正确性、优化器步骤、随机层、自定义规约、填充、拆分样本和滑动窗口。零计数时跳过反向传播是本项目采用的策略。
