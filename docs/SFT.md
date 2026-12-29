# Selective supervision from TRL packing to DDP

[中文](SFT.zh-CN.md) · [Project overview](../README.md) · [Lean API](../Packing/SFT.lean)

Which logit should learn the first word of an answer? In [source sample 0](../examples/sft/source.json), token 8 ends the prompt and token 4 starts the answer. The label at 8 is ignored. The logit **at 8** must still predict 4.

| Local position | Token | Completion | Assistant | Raw label | Target at this logit |
|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 0 | 0 | −100 | −100 |
| 1 | 8 | 0 | 1 | −100 | 4 |
| 2 | 4 | 1 | 1 | 4 | −100 |

A target is active at position `p` exactly when `p+1` exists within the same row and both masks at `p+1` equal one. A prompt may contain an earlier assistant reply. In the [chat capture](../examples/sft/chat.json) that reply at position 4 passes the assistant mask but fails the completion mask. Only four tokens from the three new answers contribute.

## Run a capture

With Lean 4.35.0 installed, run these commands from the repository root. The checked-in records need no Python dependencies.

```sh
lake build
.lake/build/bin/packing --sft examples/sft/trl.json
.lake/build/bin/packing --sft examples/sft/chat.json
.lake/build/bin/packing --sft examples/sft/singletons.json
.lake/build/bin/packing --plan-sft examples/sft/source.json | .lake/build/bin/packing --sft
.lake/build/bin/window --sft examples/sft/llama-batch.json examples/sft/llama-window.json
```

The [TRL record](../examples/sft/trl.json) uses three bins `[[1,4],[3,0],[2]]`. In execution order the cuts are `[0,6,8,13,16,17]` and the active counts are `[4,3,0]`. Divide the sum of all contributions by **7**. A bin with no active targets contributes zero. For a whole window with [all targets ignored](../examples/sft/all-ignored.json), the local policy skips backward. The unguarded model mean is NaN in the CPU probe.

The planner computes a reference trace **given** a bin order. For auditing, retain the independent source rows and record the actual batch and loss inputs. A plan alone supplies no evidence about a model run.

### JSON contract

| Required field | Meaning |
|:---|:---|
| `samples` | Nonempty source rows in original order. Each row has `input_ids`, `completion_mask` and `assistant_masks`. All three vectors have the same positive length. Token IDs are nonnegative signed-int64 values. Zero is a real token. Both masks use integers 0 and 1. Represent a disabled mask by all ones. |
| `bins` | Nonempty groups of zero-based row indices in consumption order. Every index must appear exactly once, even when rows have identical content. |
| `max_length` | Positive token capacity of each bin. Total tokens `T` and capacity must fit signed int32. The collator can flatten several bins into a single batch longer than one bin. |
| `batch` | Actual `input_ids`, `position_ids` and unshifted `labels` of shape `[1,T]`. Each sample starts at position 0 with label `-100`. |
| `trace.first_key` | At query `q` every head and layer sees exactly keys `[first_key[q],q]`. A length-`T` vector with global, zero-based indices. |
| `trace.shifted_labels` | Length-`T` targets observed at cross entropy, aligned with logits. Ignore value `-100`. |
| `trace.num_items_in_batch`, `trace.skip_backward` | Number of active prediction terms and a Boolean skip decision for the whole window. |

`--plan-sft` takes only the first three fields. Both `--sft` and `--plan-sft` accept a file or one compact JSON object per line on stdin. Input limits are 16 MiB per record and 20 digits per plain integer. Unknown and duplicate fields are rejected. Exit 0 means valid, 1 means a failed check, and 2 means a malformed record, I/O, usage or replay size error. Vector diagnostics give the flattened index, original sample, bin and local position when available.

### Controlled failures

Each record below was captured by rerunning the pinned pipeline with a deliberate change. Each command of the form `lake exe packing --sft examples/sft/NAME.json` should exit 1.

| Record | Changed input or policy | First discrepancy |
|:---|:---|:---|
| [all-ones](../examples/sft/all-ones.json) | Pass a 2D all-ones attention mask to Llama | Query 6 reads from key 0 instead of 6. All 21 gradient tensors changed in the reference run. |
| [missing-lengths](../examples/sft/missing-lengths.json) | Omit `seq_lengths` in the collator | Sample 4 starts with position 6. |
| [missed-boundary](../examples/sft/missed-boundary.json) | Restore the raw label at a row start | Logit 5 learns token 6 of another row. |
| [prompt-leak](../examples/sft/prompt-leak.json) | Disable completion-only filtering | Index 9 supervises a prompt token. |
| [missing-assistant](../examples/sft/missing-assistant.json) | Drop the assistant masks | Index 3 supervises an excluded token. |
| [mask-offset](../examples/sft/mask-offset.json) | Supply a shifted mask to the unshifted collator | Index 5 loses label 9. |
| [dense-count](../examples/sft/dense-count.json) | Normalize by `T − number of rows` | Loss and gradients are scaled by 7/12. |
| [truncated](../examples/sft/truncated.json) | Set the bin budget to 5 | TRL slices the six-token row. Whole-row validation rejects source sample 1. |

## From the checker to a proof

Import `Packing.SFT`. The shared [decoder](../Packing/SFT/Json.lean) has type `Packing.SFT.decode : String → Except String (Packing.SFT.Source × Packing.SFT.Trace)`. Apply `Packing.SFT.check` to both values. Decoding alone checks structure.

```lean
theorem packing_equivalence (h : check src t = true) :
    packedEvents t = (src.ordered.map sampleEvents).flatten

theorem checked_count (h : check src t = true) :
    t.numItems = (packedEvents t).countP active

theorem distributed_equivalence (score : Event → Rat) (h : checkWindow src t w o = true) :
    Accumulation.distributed w o (contribution src t w score) =
      independentMean score src.samples
```

1. [Source](../Packing/SFT/Source.lean) proves exact multiplicity and provenance by index. `covers_eq_sorted` justifies a sorting implementation of the coverage test. No optimality assumption about best-fit decreasing is needed.
2. [Positions](../Packing/SFT/Positions.lean) proves that a cumulative sum with signed resets gives the observed positions. Counting adjacent differences unequal to one recovers the same owners, even for consecutive singletons. `checked_visible_iff_inferred` equates that causal mask with the recorded support for every query and key.
3. [Labels](../Packing/SFT/Labels.lean) and [Equivalence](../Packing/SFT/Equivalence.lean) prove that suppressing row starts before a single shift yields independently masked targets. A `Packing.Event` contains the local position, full visible token prefix and target. Ignored logits stay in the stream. `event_permutation` compares it with the original dataset. [Compatibility](../Packing/SFT/Compatibility.lean) proves row independence and recovers full supervision.
4. [Objective](../Packing/SFT/Objective.lean) identifies the same denominator in raw labels, shifted targets, source events and per-bin counts. `accumulation_equivalence` uses the global denominator in every bin. Reordering preserves exact rational sums.
5. [Window](../Packing/SFT/Window.lean) identifies each bin with one rank-local microbatch in step-major, then rank-major order. It checks all token IDs and both masks' intersection, including ignored context. [Distributed](../Packing/SFT/Distributed.lean) reconstructs the global logit using bin index `world × (step − start) + rank`. `distributed_terms` matches the ordered terms before reduction. `distributed_equivalence` proves equality with the per-token mean in the original sample order.

For small records the two emitters write proof files containing the observed data and a `by decide` acceptance proof. The limits are 64 tokens and, for a joined proof, 16 microbatches.

```sh
lake exe packing --emit-sft-lean examples/sft/trl.json > /tmp/SFTReplay.lean
lake env lean /tmp/SFTReplay.lean
lake exe window --emit-lean --sft examples/sft/llama-batch.json examples/sft/llama-window.json > /tmp/Joined.lean
lake env lean /tmp/Joined.lean
```

## Reproduce the CPU experiments

Tested with Linux and Python 3.13. The optional suite also runs the baseline `--framework` tests. The [version pins](../requirements-sft.txt) cover the framework stack. After installation the suite uses synthetic data, a local tokenizer and random weights only.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
.venv/bin/python -m pip install --only-binary=:all: -r requirements-sft.txt
PYTHON=.venv/bin/python ./scripts/check.sh --sft
.venv/bin/python scripts/capture_sft.py --source examples/sft/source.json | .lake/build/bin/packing --sft
```

- [Capture](../scripts/capture_sft.py) exposes `capture(samples, max_length)`. A provenance column travels through TRL 0.26.2's [BFD packer](https://github.com/huggingface/trl/blob/v0.26.2/trl/data_utils.py#L645-L697). The [padding-free collator](https://github.com/huggingface/trl/blob/v0.26.2/trl/trainer/sft_trainer.py#L159-L250) handles the true `seq_lengths`. The [chat input](../examples/sft/conversations.json) additionally runs [SFTTrainer](https://github.com/huggingface/trl/blob/v0.26.2/trl/trainer/sft_trainer.py#L898-L1103) with a local generation template. A second pack with provenance must reproduce its dataset exactly.
- Transformers 4.57.3 [Llama](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py#L350-L408) runs in eager mode with no cache, dropout or explicit attention mask. [Packed position detection](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py#L637-L661) only runs under [specific conditions](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py#L734-L742). The capture requires finite probabilities and the same contiguous positive support across all four heads of both layers. It observes [Trainer's count](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/trainer.py#L5595-L5659) and intercepts the targets actually passed by [ForCausalLMLoss](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/loss/loss_utils.py#L28-L64) into cross entropy.
- [CPU comparisons](../tests/framework_sft.py) cover 28 valid batches and eight negative controls. For 26 nonempty batches they compare packed logits with independent rows, then mean loss and all 21 parameter gradients with both per-row and accumulated per-bin evaluations. Absolute tolerance is 3e−6 and relative tolerance is 3e−5. Maximum absolute differences in the reference run were 5.97e−8 for logits, 4.77e−7 for loss and 1.20e−7 for gradients, rounded up.
- [Two Gloo ranks](../tests/ddp_sft.py) run PyTorch [DDP](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html) directly with `no_sync` on the first step. The [batch](../examples/sft/llama-batch.json) and [window](../examples/sft/llama-window.json) have 25 tokens, counts `[2,4,3,0]` and local scaling `2/9`. Both ranks compare their synchronized gradients with a fresh model evaluating individual rows. The observed maximum gradient delta was below 3.36e−8.
- The standard-library [offline suite](../tests/sft.py) checks 2,532 small mask and packing layouts and 17,724 field mutations. It also checks partial windows, skipped updates and a modified prompt with identical prediction targets that passes the standalone window check and fails the joined one.

### Trust boundary

The Lean proofs begin at typed observations. They assume faithful capture of the source masks, row provenance, batches, loss inputs, synchronization and contiguous causal support. The code checks the bin witness, while the upstream heuristic, chat template, JSON parser and tensor execution remain outside the proof. The CPU probe is bounded to 512 tokens and IDs 0–63. TRL warns about padding-free training outside its supported FlashAttention variants. This experiment checks the specific eager CPU path directly. It gives no guarantee for other versions, kernels or attention modes.

The exact objective assumes fixed weights and identical deterministic contributions for a given event. A contribution may represent a loss or one gradient coordinate under linear accumulation and ordinary DDP averaging. The proofs exclude floating-point error, autograd correctness, optimizer steps, stochastic layers, custom reduction hooks, padding, partial-row packing and sliding windows. The zero-count skip rule is a local policy.
