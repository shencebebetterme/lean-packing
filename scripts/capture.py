#!/usr/bin/env python3
"""Capture an actual CPU collator, SDPA support probe, and shifted loss targets."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
import torch.nn.functional as F
import transformers
from transformers import DataCollatorWithFlattening
from transformers.loss.loss_utils import ForCausalLMLoss

ROOT = Path(__file__).resolve().parents[1]
COLLATE = DataCollatorWithFlattening(
    return_tensors="pt",
    return_position_ids=True,
    return_seq_idx=True,
    return_flash_attn_kwargs=True,
    separator_id=-100,
)


def attention_probe(seq_idx, lengths, rng):
    """Read support back from SDPA with zero scores and identity values."""
    n = sum(lengths)
    same = seq_idx[:, None] == seq_idx[None, :]
    keep = same.tril()
    zero = torch.zeros((1, 1, n, 4), dtype=torch.float64)
    values = torch.eye(n, dtype=torch.float64)[None, None]
    probe = F.scaled_dot_product_attention(zero, zero, values, attn_mask=keep)
    visible = probe[0, 0] > 0
    first = visible.int().argmax(dim=1)
    columns = torch.arange(n)
    contiguous = (columns >= first[:, None]) & (columns <= columns[:, None])
    if not torch.equal(visible, keep) or not torch.equal(visible, contiguous):
        raise ValueError("attention support cannot be represented as [first_key[q], q]")

    # A second run uses nonconstant scores. Compare the forward pass and
    # gradients against one independent triangular SDPA call per sample.
    def rand():
        return torch.randn(1, 2, n, 5, generator=rng, dtype=torch.float64, requires_grad=True)

    q, k, v = rand(), rand(), rand()
    joined = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
    parts = [x.split(lengths, dim=2) for x in (q, k, v)]
    separate = torch.cat([
        F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
        for qs, ks, vs in zip(*parts)
    ], dim=2)
    torch.testing.assert_close(joined, separate, atol=1e-11, rtol=1e-11)
    for left, right in zip(
        torch.autograd.grad(joined.square().sum(), (q, k, v)),
        torch.autograd.grad(separate.square().sum(), (q, k, v)),
    ):
        torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-10)
    return first.tolist()


def loss_probe(samples, labels, rng):
    """Observe the actual target tensor passed to cross_entropy."""
    vocab = max(max(xs) for xs in samples) + 2
    n = labels.numel()
    logits = torch.randn(1, n, vocab, generator=rng, requires_grad=True)
    with patch.object(F, "cross_entropy", wraps=F.cross_entropy) as ce:
        observed = ForCausalLMLoss(logits, labels, vocab)
    ce.assert_called_once()
    shifted = ce.call_args.args[1].tolist()
    if ce.call_args.kwargs["ignore_index"] != -100:
        raise ValueError("unexpected ignore index")
    count = n - len(samples)
    if count == 0:
        if not torch.isnan(observed):
            raise ValueError("unexpected result from the all-ignored mean")
        return shifted

    # A token-normalized mean, including zero terms for singleton rows.
    total = 0
    offset = 0
    for xs in samples:
        if len(xs) > 1:
            scores = logits[0, offset:offset + len(xs) - 1]
            total = total + F.cross_entropy(scores, torch.tensor(xs[1:]), reduction="sum")
        offset += len(xs)
    independent = total / count
    torch.testing.assert_close(observed, independent, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        torch.autograd.grad(observed, logits)[0],
        torch.autograd.grad(independent, logits)[0],
        atol=1e-7, rtol=1e-6,
    )
    return shifted


def capture(samples):
    if not samples or not all(isinstance(row, list) and row for row in samples):
        raise ValueError("expected nonempty samples")
    lengths = list(map(len, samples))
    if sum(lengths) > 128 or any(
        type(x) is not int or x < 0 or x > 4095 for row in samples for x in row
    ):
        raise ValueError("CPU probe limits are 128 tokens and IDs from 0 to 4095")
    raw = COLLATE([{"input_ids": row} for row in samples])
    for key in ("input_ids", "labels", "position_ids"):
        if raw[key].dtype != torch.int64:
            raise ValueError(f"wrong dtype for {key}")
    for key in ("seq_idx", "cu_seq_lens_q", "cu_seq_lens_k"):
        if raw[key].dtype != torch.int32:
            raise ValueError(f"wrong dtype for {key}")
    rng = torch.Generator().manual_seed(1729)
    trace = {
        "causal": True,
        "first_key": attention_probe(raw["seq_idx"][0], lengths, rng),
        "shifted_labels": loss_probe(samples, raw["labels"], rng),
    }
    batch = {k: v.tolist() if torch.is_tensor(v) else v for k, v in raw.items()}
    return {"samples": samples, "batch": batch, "trace": trace}


def sweep():
    """All ordered nonempty partitions of up to seven tokens."""
    records = []
    for n in range(1, 8):
        for mask in range(1 << (n - 1)):
            samples = [[]]
            for i in range(n):
                if i and (mask >> (i - 1)) & 1:
                    samples.append([])
                samples[-1].append((mask + i) % 5)
            records.append(capture(samples))
    result = subprocess.run(
        [ROOT / ".lake/build/bin/packing"], text=True, capture_output=True,
        input="".join(json.dumps(record) + "\n" for record in records),
    )
    reports = [json.loads(row) for row in result.stdout.splitlines()]
    if result.returncode or len(reports) != len(records) or not all(r["valid"] for r in reports):
        raise ValueError([r for r in reports if not r["valid"]] or result.stderr)
    print(f"{len(records)} CPU framework traces accepted, including singleton-only batches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=ROOT / "examples/samples.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if torch.__version__.split("+")[0] != "2.8.0" or transformers.__version__ != "4.57.3":
        parser.error("the reference capture uses torch 2.8.0 and transformers 4.57.3")
    print(f"Transformers {transformers.__version__}, torch {torch.__version__}, CPU")
    torch.set_num_threads(1)
    source = json.loads(args.samples.read_text())
    if set(source) != {"samples"}:
        parser.error("expected a single samples field")
    record = capture(source["samples"])
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    if args.sweep:
        sweep()


if __name__ == "__main__":
    main()
