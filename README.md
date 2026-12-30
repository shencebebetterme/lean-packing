# Lean Sequence Packing

Check packed training and batched decoding against independent runs of the same sequences.

[中文](README.zh-CN.md) · [Cached decoding](#cached-decoding-across-a-changing-batch) · [Training batches](#read-the-proof) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

> **Two requests swapped rows. The last layer missed the swap, changing 40 of 80 logits while all ten greedy choices stayed the same.**

When changing a dynamic batch scheduler, check that keys and values follow each request through every layer. These CPU Llama captures let you compare a [correct swap](examples/kv/swap.json) with an [injected fault](examples/kv/stale.json) and locate the first visible key that came from the wrong row.

Run offline from the repository root with the [pinned Lean toolchain](lean-toolchain) and Python 3.10+. Only the Python standard library is needed.

```sh
lake build Packing.KV
python3 -S scripts/kv.py examples/kv/swap.json

# Counterexample, expected exit 1
python3 -S scripts/kv.py examples/kv/stale.json
```

The [checker](scripts/kv.py) accepts the correct swap (exit 0). The fault produces `cache_history` (exit 1), with 40 `logit_changes` and zero `greedy_changes`.

In frame 1, row 0 now belongs to request 1. At layer 1, slot 1, the first key channel reads −288 instead of −863 in units of 10⁻⁴. Check that every layer applies `index_select` with `[1, 0]` to both K and V during the swap.

[Lean](Packing/KV.lean) checks the recorded reads, cache and scores on this grid, assuming faithful capture and reliable per-request references. Exit 2 signals an input, certificate or tool error.

## Read the proof

Check packed causal language-model batches against separate training samples. Lean 4 verifies attention boundaries, prediction targets and supervision masks. The DDP checks trace loss and gradient normalization back to valid tokens across accumulation windows.

[Replay a proof](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-seq-packing)

[`packing_equivalence`](Packing/Equivalence.lean) compares two complete, ordered lists of events. An event consists of the local position, visible tokens in key order and the target or ignore value. This includes all ignored events.

```lean
theorem packing_equivalence (h : check rows t = true) :
    packedEvents t = (rows.map independentEvents).flatten
```

| Source | What follows from the model |
|:---|:---|
| [Layout](Packing/Layout.lean) | `cu_step` computes the bounds of every sample. `partition` proves unique coverage. `flatten_token` recovers the original token. |
| [Attention](Packing/Attention.lean) | `owner_at` and `position_at` recover the source coordinates. `visible_iff_attends` equates contiguous mask support with the cut-based mask. `attends_iff_local` preserves every same-sample causal edge and excludes every other edge. |
| [Loss](Packing/Loss.lean) | `shift_packed` equates one global shift with independent targets. `boundary_iff` identifies exactly the ignored logits. `no_cross_sample_target` identifies the source of each active target. |
| [Check](Packing/Check.lean) | `check_iff` connects executable acceptance to an admissible input and the full canonical trace. `checked_cuts`, `checked_maximum`, `checked_local`, `checked_labels` and `checked_loss_edge` specialize the guarantees to accepted records. |
| [Equivalence](Packing/Equivalence.lean) | `sample_noninterference` allows changing surrounding samples or moving a retained row. `fold_equivalence` covers any deterministic left fold over the events, preserving reduction order. |
| [Counterexamples](tests/Counterexamples.lean) | Small kernel-checked witnesses show the failures above, a merged partition, empty rows and singleton-only batches. |

For a small record, ask Lean to replay the **observed** values. The emitted file uses `by decide` to check the concrete observation and applies the universal equivalence theorem.

```sh
lake exe packing --emit-lean examples/transformers.json > /tmp/PackingReplay.lean
lake env lean /tmp/PackingReplay.lean
```

## Selective supervision with TRL and Llama

In the [captured batch](examples/sft/trl.json), TRL reorders five examples into three bins of eight tokens or fewer. Only **7 of 17** positions predict a target. A prompt can supply the context for a prediction even when its own label is ignored. The next token must belong to the same example and pass both the completion and assistant masks.

```sh
lake exe packing --sft examples/sft/trl.json
lake exe packing --sft examples/sft/chat.json
lake exe window --sft examples/sft/llama-batch.json examples/sft/llama-window.json
# Expected exit 1. Query 6 sees keys from a previous sample.
lake exe packing --sft examples/sft/all-ones.json
```

The [all-ones control](examples/sft/all-ones.json) adds a 2D attention mask. In the pinned CPU Llama run, the positions and labels stay correct, but all 21 parameter tensors receive different gradients. The [position proof](Packing/SFT/Positions.lean) explains how the model recovers sample indices when the mask is absent.

The [joined proof](Packing/SFT/Distributed.lean) follows each active prediction through packing, rank assignment and global normalization. It proves equality with the mean over active tokens in the original samples for any exact rational score of an event. The [SFT guide](docs/SFT.md) covers the JSON interface, eight controlled failures from model runs, kernel replay, the two-rank CPU experiment and the optional `./scripts/check.sh --sft` suite.

## Two boundary errors

A position reset alone can still leave a global attention triangle. A correct attention mask can still leave a loss term across a sample boundary. The checker examines both.

## Gradient accumulation across DDP ranks

The separate [window checker](Window.lean) checks one full or final partial window, including packed prompt/completion masks. The [two-rank CPU capture](examples/ddp.json) has active target counts **3, 0, 1, 1**. DDP averages gradients across two ranks. Each local summed loss therefore uses a multiplier of **2/5**. Averaging microbatch means instead gives the first microbatch a multiplier of 2/12 and changes both loss and gradient.

```sh
lake exe window examples/ddp.json
lake exe window examples/empty.json
lake exe window examples/tail.json
lake exe window --emit-lean examples/ddp.json > /tmp/WindowReplay.lean
lake env lean /tmp/WindowReplay.lean
# Expected exit 1, denominator 12 instead of 5 at microbatch 0
lake exe window examples/local-mean.json
```

The command reads one JSON file. Status 0 means accepted, 1 indicates a semantic mismatch and 2 indicates input, usage, I/O or proof-size errors. Reports use JSON on stdout. Proof mode writes Lean source on success and diagnostics to stderr on failure. Use plain integers up to 20 digits and files up to 16 MiB. Proof emission supports up to 16 microbatches, 64 samples and 64 tokens.

- `world` and `accumulation` are positive. `start` is a zero-based aligned dataloader step below `total`. The window spans `min(accumulation, total - start)` steps. Supply exactly one batch per rank per step in step-major, then rank-major order.
- `batches` contains lists of packed samples. Each sample is a list of `[token_id, completion]` pairs. The independent reference uses a successor only if its completion bit is true and it belongs to the same sample. The first token of each sample can never be a target. Empty batches and all-ignored ranks contribute zero.
- `micros` records `step`, `rank`, logit-aligned `targets` (ignore = −100), active `count`, exact loss scale `numerator` and `denominator`, and backward `sync`. For a positive `global_count`, use the literal pair (world, global_count) and sync on the final step, even on empty ranks. An entirely [empty window](examples/empty.json) requires (0, 1), no synchronization and `update=false`. The [last window](examples/tail.json) has one step.

[`normalized`](Packing/Accumulation.lean) proves equality with the mean over all active tokens for **any** rational-valued contribution per step, rank, logit and target. Instantiate it with a loss or each gradient coordinate. Both objectives return `none` on an empty window. The emitted certificate checks the supplied values by kernel reduction. The proof assumes identical per-token contributions, fixed parameters during accumulation, linear gradients and ordinary DDP averaging. Source data, window boundaries, capture fidelity, JSON parsing and framework execution are trusted. This model excludes floating-point error, autograd correctness, attention isolation, custom reduction hooks, clipping and optimizer updates. Use the joined SFT mode above to check the source tokens, mask intersection and attention as well.

### Check the observed losses and gradients

The [backward-hook failure](examples/measured/bad-backward.json) has exactly the same window metadata as the [good run](examples/measured/ddp.json). Both report a forward loss of **4 bits**. A PyTorch hook halves the gradients, giving a maximum absolute error of **0.09921875**. The first discrepancy is microbatch 0, coordinate 17. The observed value is 0.025 and the model gives 0.05. Use measured mode for numeric evidence. The plain window command checks the schedule, masks and scaling metadata only.

```sh
lake build
.lake/build/bin/window --measured examples/measured/ddp.json
.lake/build/bin/window --emit-lean --measured examples/measured/ddp.json > /tmp/Measured.lean
python3 scripts/verify_window.py --measured --certificate /tmp/Measured.lean examples/measured/ddp.json
# Expected exit 1 for a gradient-only fault
.lake/build/bin/window --measured examples/measured/bad-backward.json
```

[The verifier](scripts/verify_window.py) also accepts a plain window or `--sft BATCH.json WINDOW.json`. It snapshots the input files, regenerates proof source from the local build and runs Lean on that fresh source. With `--certificate FILE` it first compares the supplied bytes with the regenerated file. Even adding a newline to either JSON input invalidates the old certificate, with exit 1 and `certificate_mismatch`. The input bytes appear as hex comments and the typed data appear in the theorem. Only the trusted emitter's output goes to Lean. The pairing check is external to the kernel. It binds the capture as supplied and does not authenticate its origin.

A measured record has two required objects, `window` as above and `probe` containing the following observations.

| Field | CPU capture |
| --- | --- |
| `weight_bits` | 64 row-major exponents of the 8×8 float64 embedding with logits −exponent × ln(2). Each row cyclically shifts probabilities [64,32,16,8,4,2,1,1]/128 by the input ID. IDs are 0–7. |
| `locals` | One object per microbatch in schedule order. `input_ids` and unshifted `labels` come from the packed tensors. `values` contains scaled local loss and the 64 local parameter gradients recorded by a hook before accumulation. `after_backward` contains the 64 accumulated gradients, synchronized on the last step. |
| `single`, `ranks` | Independent single-process vector and one `{rank, values}` per Gloo rank in rank order. Values are global mean loss followed by all synchronized gradients. All result vectors, including the local hooks, are empty on a skipped window. |

Coordinate 0 is cross-entropy converted to bits. Coordinates 1–64 are gradients of the original natural-log loss in row-major order. All outputs use nearest integers in units of 10⁻¹². The checker uses exact integer cross-products, so the selected local and global means must be representable on that grid. A nonrepresentable third fails. [`measured_mean`](Packing/Measured.lean) derives the result for every measured coordinate from the local score calculations and recorded reductions. [`source_mean`](Packing/Measured.lean) recovers the same mean by looking only at adjacent tokens within each original sample. It neither consumes the shifted labels nor reconstructs rank indices in that reference calculation.

The model takes dyadic probabilities, negative log-base-2 loss and the softmax-minus-one-hot derivative as its scoring rules. Floating-point evaluation, rounding to the grid, hook provenance and the framework implementation remain trusted. A matching record only certifies the recorded grid values for this model. It gives no numerical guarantee for arbitrary Llama weights or kernels.

Using the Python environment below, `PYTHON=.venv/bin/python ./scripts/check.sh --framework` runs the [two-rank Gloo capture](scripts/capture_ddp.py) and compares four metadata and five measured records byte for byte. The capture also compares unrounded float64 mean loss and every gradient with an independent per-pair evaluation (absolute and relative tolerance 1e−12). The [microbatch-mean control](examples/measured/local-mean.json) must change loss and maximum gradient error by more than 1e−3. The [offline regressions](tests/measured.py) independently reconstruct the source-pair scores and change each coordinate, including the case where every rank and the reference agree on a wrong result.

## Try a fully supervised capture

Use Lean 4.35.0 via the pinned [toolchain](lean-toolchain). The default suite also needs Bash and Python 3.10+ with only the standard library.

```sh
lake exe packing examples/transformers.json
./scripts/check.sh
```

The [captured batch](examples/transformers.json) contains three samples, six tokens and three supervised predictions. The cumulative lengths are `[0,3,4,6]`. Each pair of adjacent values describes a half-open interval.

| Query index | Sample | Input ID | Local position | Allowed key indices | Label before shift | Target at this logit |
|---:|---:|---:|---:|:---|---:|---:|
| 0 | 0 | 11 | 0 | 0 | −100 | 12 |
| 1 | 0 | 12 | 1 | 0, 1 | 12 | 13 |
| 2 | 0 | 13 | 2 | 0, 1, 2 | 13 | −100 |
| 3 | 1 | 21 | 0 | 3 | −100 | −100 |
| 4 | 2 | 31 | 0 | 4 | −100 | 32 |
| 5 | 2 | 32 | 1 | 4, 5 | 32 | −100 |

The first label of each sample is `-100`. After shifting, that mask lands on the **last logit of the preceding sample**. Right padding by one ignore value covers the final logit of the batch. The singleton at index 3 contributes no prediction. If all samples are singletons, the structure is valid and the report sets `empty_loss` to `true`. Skip the token mean in that case to avoid a zero denominator.

Try these negative examples individually. Each exits with status 1.

```sh
lake exe packing examples/leaky-attention.json
lake exe packing examples/unmasked-boundary.json
lake exe packing examples/unshifted-loss.json
```

- [Leaky attention](examples/leaky-attention.json) allows query 3 to read keys 0–2 from an earlier sample, even though the position IDs are correct.
- [Unmasked boundary](examples/unmasked-boundary.json) trains logit 2 on token 21 from the next sample. The labels and the shifted targets agree internally.
- [Unshifted loss](examples/unshifted-loss.json) feeds raw labels to loss. The first target should be 12.


## Full-supervision format and scope

The source rows are part of the evidence. A trace with matching flat token IDs and a different partition must fail. Keep the source rows independent of the packed result.

| JSON field | Contract |
|:---|:---|
| `samples` | A nonempty list of nonempty token-ID lists. Total length `T ≤ 2³¹−1`. Nonnegative token IDs fit signed int64. Every supplied token is real, including zero. |
| `batch.input_ids`, `batch.labels`, `batch.position_ids` | Integer arrays of shape `[1,T]`, int64 in the reference capture. Full next-token supervision, zero-based positions, `-100` separator. |
| `batch.seq_idx` | Zero-based owner of every token, shape `[1,T]`, int32. |
| `batch.cu_seq_lens_q`, `batch.cu_seq_lens_k` | Equal int32 vectors of length `B+1` for `B` samples. Start at zero, increase strictly and end at `T`. |
| `batch.max_length_q`, `batch.max_length_k` | The exact longest sample length. |
| `trace.causal`, `trace.first_key` | `true` and a length-`T` vector. Query `q` sees precisely the closed interval `[first_key[q], q]`. |
| `trace.shifted_labels` | A length-`T` vector of targets observed at loss, aligned with logits. |

The `batch` object uses [Transformers’ flattening collator](https://huggingface.co/docs/transformers/en/main_classes/data_collator#transformers.DataCollatorWithFlattening) with optional metadata enabled. `samples` and `trace` are local capture fields. The cumulative lengths correspond to the `cu_seqlens_q/k` convention of [FlashAttention’s variable-length interface](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py#L1321-L1372) for equal Q/K lengths, causal self-attention and unlimited context.

The proof starts from typed values. The JSON adapter, capture provenance, tensor dtypes and actual kernels are outside the proof. The mask representation requires contiguous causal support. Validate that property before recording the first key. A minimum index cannot encode holes. This full-supervision mode excludes padding, custom prompt masks, supplied pre-shifted labels, sliding windows and unequal Q/K lengths. The proof does not cover GPU execution, numerical rounding, stochastic layers, model weights or optimizer updates.

## CLI and local validation

```sh
lake exe packing --plan examples/samples.json
.lake/build/bin/packing --plan examples/samples.json | .lake/build/bin/packing
```

`--plan` produces a reference record from a file with only `samples`. For checking, pass one JSON file or send one compact JSON record per line on stdin. The CLI rejects extra or duplicate fields and requires plain integer literals of at most 20 digits. Records are limited to 16 MiB and proof emission to 64 tokens. Status 0 denotes success, 1 a semantic violation and 2 an input, usage or I/O error. For multiple records the highest status wins. Diagnostic indices are zero-based along the flattened vector.

[The default suite](scripts/check.sh) builds every module, inspects theorem dependencies, runs `leanchecker`, replays a concrete proof and verifies that tampering breaks it. Its [independent Python oracle](tests/check.py) enumerates all 511 ordered positive-length partitions of one to nine tokens, changes each of the 11 fields in turn and checks 5,621 rejections. It also exercises malformed input, shape and integer boundaries. Once the Lean toolchain is installed, the default suite runs offline.

### Optional CPU reproduction

The following setup was tested on Linux with Python 3.13. The capture requires no pretrained model, GPU or dataset.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
.venv/bin/python -m pip install --only-binary=:all: 'transformers==4.57.3'
PYTHON=.venv/bin/python ./scripts/check.sh --framework
```

[The capture script](scripts/capture.py) runs the pinned [collator implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/data/data_collator.py#L1878-L1962). It builds a same-owner triangular mask, probes [PyTorch CPU SDPA](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html) with zero scores and identity values, and checks every recovered attention interval. It observes the tensor passed from [`ForCausalLMLoss`](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/loss/loss_utils.py#L42-L64) into [cross entropy](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.cross_entropy.html).

The optional suite compares the capture byte for byte, checks another 127 ordered partitions through seven tokens, and compares packed and per-row outputs and gradients within explicit tolerances. For all-ignored targets it checks the observed NaN mean and skips the loss gradient comparison. The CPU probe is deliberately small, up to 128 tokens with IDs from 0 to 4095.

## Cached decoding across a changing batch

A two-layer CPU Llama prefills two prompts of different lengths. The requests swap rows and append two tokens each. Only the longer request remains for the final call. At logical position 2, the shorter request reads its oldest key from physical slot 1 because slot 0 is left padding.

| CPU observation | Result on the recorded grid |
| --- | --- |
| [Row swap](examples/kv/swap.json) | All ten queries agree with independent, uncached execution. The trace includes 352 observed K/V scalars across three snapshots. |
| [Different schedule](examples/kv/compact.json) | Eight queries agree. A retained six-token request changes its peer, padding, request ID and chunk boundaries. |
| [Missing layer swap](examples/kv/stale.json) | The previous cache came from the wrong row. All logits after prefill change. |
| [Hole in the mask](examples/kv/hole.json) | Layer 0 reads slots [0, 2, 3] instead of [0, 1, 2, 3]. This changes 22 logits. |
| [Default positions](examples/kv/positions.json) | The left-padded request starts at rotary position 1. It violates the zero-based logical position contract even though all 80 logits agree. |
| [Identical prompts](examples/kv/equal.json) | Both layers swap keys and values using `[1, 0]`. The two requests have different identities. |
| [Skipped gather](examples/kv/skipped.json) | The last layer performs no selection. All 96 cache scalars and 32 logits still agree with the identical-prompt run. |
| [Wrong gather](examples/kv/wrong.json) | The last layer selects `[0, 1]`. The caller still requests `[1, 0]`. Every measured value agrees. |

The capture harness injects the gather faults and mask hole. The position case uses the model's default positions. A position offset can preserve the scores in this experiment. These cases illustrate the caller's contract with the model.

### Replay the cache evidence

With the pinned Lean toolchain and Python 3.10+, these commands run offline.

```sh
lake build
out=$(mktemp -d)
python3 -S scripts/kv.py examples/kv/swap.json --write "$out/Swap.lean"
python3 -S scripts/kv.py examples/kv/swap.json --verify "$out/Swap.lean"
python3 -S scripts/kv.py examples/kv/compact.json
python3 -S scripts/kv.py examples/kv/equal.json
# Each issue and verification returns 1 for a kernel-checked refusal.
for name in stale skipped wrong; do
    for mode in --write --verify; do
        status=0
        python3 -S scripts/kv.py "examples/kv/$name.json" "$mode" "$out/$name.lean" || status=$?
        test "$status" -eq 1 || exit 1
    done
done
```

[The CLI](scripts/kv.py) prints JSON and runs Lean with `--trust=0` for both acceptance (0) and refusal (1). Exit 2 covers malformed inputs, stale certificates, tool or I/O errors. Write to a new path. Verification compares the supplied bytes with a regenerated certificate before compiling only the fresh source. A SHA-256 comment binds the original JSON bytes, so moving the file is fine and appending a newline requires reissuance. The kernel checks the typed data. The adapter and byte comparison are trusted.

[The Lean library](Packing/KV.lean) reconstructs the expected gather vector from consecutive request orders. `routed` checks the complete operation log, including empty logs at prefill. `origins` proves that each later row selects an existing parent with the same request ID on every layer's K and V tensors. The retained prefix equals that parent's complete cache, including padding. A visible history mismatch still reports `cache_history` first. An incorrect operation with matching measurements reports `layer_gather`.

`snapshot` reconstructs each unpadded cache prefix by induction. `decode_equivalence` follows the observed read indices into those physical snapshots and proves that each request's entire event stream equals the independent full pass. `read_at` recovers the key and value for any layer and causal index, with no future reads. `reschedule` applies to the retained request in the swap and compact runs. When the reference follows greedy decoding, `greedy_decode` proves each cached continuation token is selected by the previous score vector, including across chunk boundaries. Teacher-forced continuations can pass the general cache check with `greedy_reference=false`.

All eight certificates prove the measurement counters. The stale history, mask hole and position cases each prove an event-stream discrepancy. For the two faulty identical-prompt runs the kernel proves both `sameEvents` and `notRouted`. The [offline controls](tests/kv_controls.lean.in) refute `Origins` for each, prove equality of every field except the gather log, and separately replace a key with a future key from the same chunk.

### Record format and limits

- Supply `layers`, `headDim`, `vocab`, `requests` and `frames`. One independent request has a positive `prompt` length and ordered `steps`. Every step contains an input `token`, a `kv` cell and its full `logits` vector. A cell is a layer-ordered list of `{key, value}` vectors of length `headDim`. K/V channels and logits are signed int32 counts of 10⁻⁴.
- A frame records the number of new physical columns (`width`) and physical `rows`. Each row gives a zero-based `request` index, the caller's preceding row index as `parent` (null at prefill), a complete post-update `cache` in slot order including padding, and real `queries`. The first frame left-pads each prompt to its width. Every live request advances by the entire width of each later frame until it finishes. A finished request must disappear.
- Every frame requires `gathers` in layer order. Each `key` and `value` lists all batch-axis `index_select` calls on that tensor. For two rows, `[[1,0]]` is one swap, `[[0,1]]` is one identity selection and `[]` means no call. This profile requires zero calls at prefill and exactly one per tensor thereafter, including identity selections. Recapture older files that lack these observations.
- A query contains `token`, zero-based rotary `position`, physical `slot`, `reads` listing all visible physical slots in order per layer, and `logits`. For the short prompt at position 2 in the swap, slot 0 is padding, slots 1–3 are visible and slot 4 is a future token from the same chunk.
- The bounded adapter accepts UTF-8 JSON up to 256 KiB and 8,192 typed values including containers. Lists have at most 64 entries and non-measurement integers lie in 0–64. Use exact field names and integer literals. Unknown fields, duplicates, floats and booleans fail closed.

[Recapture](scripts/capture_kv.py) with the CPU environment above, using torch 2.8.0+cpu and transformers 4.57.3.

```sh
out=$(mktemp -d)
.venv/bin/python scripts/capture_kv.py --out "$out/cpu"
diff -r examples/kv "$out/cpu"
PYTHON=.venv/bin/python ./scripts/check.sh --framework
```

The capture generates continuations greedily without a cache and runs a separate full pass per request. It then feeds the same token chunks through Transformers `DynamicCache`. During each reorder, `TorchDispatchMode` records the actual `aten.index_select` indices by tensor identity. The probe verifies that the resulting K and V objects are installed on their original cache layers. It rejects unsupported replacements and in-place operations during reorder. Hooks inspect rotary positions, cache positions, post-RoPE keys, values and additive masks at eager attention. The capture checks the observed support and that rounding preserves argmax.

The [extended CPU test](tests/framework_kv.py) runs 16 schedules with 213 queries, including a gather across four identical prompts. It also changes the underlying layer implementation without changing the caller's plan. Missing, incorrect or repeated value selections fail the checker. Discarding a selected tensor fails capture.

The proof assumes faithful capture, trusted request identities and independent references. It concerns a shared integer grid and causal support, with one KV head and identical support across query heads. The observed operations cover the pinned eager CPU reorder path. The proof excludes floating-point arithmetic, rounding, collector authenticity, GPU kernels, paging, sliding windows, beam branching and mid-run admission.
