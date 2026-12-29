"""Offline comparisons between TRL, a tiny CPU Llama, and the Lean checker."""

import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from capture_sft import EXAMPLES, MASKS, collate, make_trainer, observed, pack, prepare_chat

import torch
import torch.nn.functional as F
from transformers.masking_utils import find_packed_sequence_indices

BIN = ROOT / ".lake/build/bin/packing"
CPU = torch.device("cpu")
ATOL, RTOL = 3e-6, 3e-5


def versions():
    for line in (ROOT / "requirements-sft.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, pinned = line.split("==")
            actual = version(name)
            if actual.split("+")[0] != pinned:
                raise RuntimeError(f"expected {name} {pinned}, found {actual}")


def gradients(model, loss):
    return torch.autograd.grad(loss, tuple(model.parameters()))


def max_delta(x, y):
    torch.testing.assert_close(x, y, rtol=RTOL, atol=ATOL)
    return float((x.detach() - y.detach()).abs().max())


def independent(model, samples):
    """Run each sample alone and index the CE terms from source masks directly."""
    logits, terms = [], []
    for row in samples:
        tokens = torch.tensor(row["input_ids"])
        scores = model(input_ids=tokens[None]).logits[0]
        logits.append(scores)
        for i in range(1, len(tokens)):
            if row["completion_mask"][i] == 1 and row["assistant_masks"][i] == 1:
                terms.append(F.cross_entropy(scores[i - 1], tokens[i]))
    return logits, terms


def verify(trainer, samples, bins, limit, pieces, collator=collate):
    model = trainer.model
    record, joined, loss = observed(trainer, samples, bins, limit, collator(pieces))
    isolated, terms = independent(model, samples)
    order = [i for b in bins for i in b]
    expected = torch.cat([isolated[i] for i in order])
    positions = torch.tensor(record["batch"]["position_ids"])
    inferred = find_packed_sequence_indices(positions)
    assert inferred.tolist() == [[s for s, i in enumerate(order) for _ in samples[i]["input_ids"]]]
    stats = {"logit": max_delta(joined[0], expected), "active": len(terms)}
    assert record["trace"]["num_items_in_batch"] == len(terms)
    assert record["trace"]["skip_backward"] == (not terms)

    # Each physical bin is also a microbatch. Trainer computes ONE denominator
    # for the accumulation window, even if a bin has no supervised targets.
    batches = [collator([part]) for part in pieces]
    batches, denom = trainer.get_batch_samples(iter(batches), len(batches), CPU)
    assert int(denom) == len(terms)
    counts = [int(batch["labels"].ne(-100).sum()) for batch in batches]
    stats["counts"] = counts
    if not terms:
        return record, stats
    independent_loss = torch.stack(terms).mean()
    parts = [trainer.compute_loss(model, batch, num_items_in_batch=denom) for batch in batches]
    accumulated = torch.stack(parts).sum()
    for part, n in zip(parts, counts, strict=True):
        if n == 0:
            assert part.item() == 0.0
    stats["mean"] = float(loss.detach())
    stats["loss"] = max(max_delta(loss, independent_loss), max_delta(loss, accumulated))
    packed_grad = gradients(model, loss)
    stats["tensors"] = len(packed_grad)
    stats["gradient"] = max(
        max_delta(a, b)
        for compared in [independent_loss, accumulated]
        for a, b in zip(packed_grad, gradients(model, compared), strict=True)
    )
    local_means = [float(p.detach()) * len(terms) / n for p, n in zip(parts, counts, strict=True) if n]
    stats["unweighted"] = sum(local_means) / len(local_means)
    return record, stats


def wrong_runs(trainer, samples, bins, limit, pieces):
    """Run the upstream model again with one controlled fault per record."""
    batch = collate(pieces)
    good, logits, loss = observed(trainer, samples, bins, limit, batch)
    correct_grad = gradients(trainer.model, loss)

    # Supplying the wrong mask prevents this model from inferring block boundaries.
    leaky, bad_logits, bad_loss = observed(trainer, samples, bins, limit, batch, "all-ones")
    assert not torch.allclose(logits, bad_logits) and not torch.allclose(loss, bad_loss)
    bad_grad = gradients(trainer.model, bad_loss)
    changed = sum(not torch.allclose(a, b) for a, b in zip(correct_grad, bad_grad, strict=True))
    assert changed
    print(f"All-ones attention changed {changed}/{len(bad_grad)} gradient tensors")

    # This normalization is correct for the dense profile but wrong for SFT.
    dense, _, diluted = observed(trainer, samples, bins, limit, batch, "dense-count")
    n = good["trace"]["num_items_in_batch"]
    incorrect = dense["trace"]["num_items_in_batch"]
    assert incorrect != n
    max_delta(diluted * incorrect, loss * n)
    for expected, actual in zip(correct_grad, gradients(trainer.model, diluted), strict=True):
        max_delta(expected * n, actual * incorrect)

    # Remove one raw label ignore and let Trainer recount and shift targets.
    missed = deepcopy(batch)
    boundary = len(samples[bins[0][0]]["input_ids"])
    missed["labels"][0, boundary] = missed["input_ids"][0, boundary]
    leaked, _, _ = observed(trainer, samples, bins, limit, missed)
    assert leaked["trace"]["shifted_labels"][boundary - 1] == int(missed["input_ids"][0, boundary])

    # Exercise possible data-pipeline mistakes through the actual collator.
    prompt, _, _ = observed(trainer, samples, bins, limit, collate(pieces, completion=False))
    no_assistant = [{k: v for k, v in part.items() if k != "assistant_masks"} for part in pieces]
    roles, _, _ = observed(trainer, samples, bins, limit, collate(no_assistant))
    # A logit-aligned mask supplied as a raw label mask moves supervision one token early.
    misplaced = deepcopy(pieces)
    for part in misplaced:
        start = 0
        for n_tokens in part["seq_lengths"]:
            end = start + n_tokens
            part["completion_mask"][start:end] = part["completion_mask"][start+1:end] + [0]
            start = end
    offset, _, _ = observed(trainer, samples, bins, limit, collate(misplaced))
    missing = [{k: v for k, v in part.items() if k != "seq_lengths"} for part in pieces]
    merged, _, _ = observed(trainer, samples, bins, limit, collate(missing))
    truncated_bins, truncated = pack(samples, 5, allow_truncation=True)
    cut, _, _ = observed(trainer, samples, truncated_bins, 5, collate(truncated))
    assert len(cut["batch"]["input_ids"][0]) < logits.size(1)
    return {
        "all-ones": leaky, "dense-count": dense, "missed-boundary": leaked,
        "prompt-leak": prompt, "missing-assistant": roles, "mask-offset": offset,
        "missing-lengths": merged, "truncated": cut,
    }


def random_batches():
    rng = random.Random(517)
    for mode in ((), ("completion_mask",), ("assistant_masks",), MASKS):
        for k in range(6):
            rows = []
            for _ in range(k + 1):
                n = rng.randrange(1, 10)
                row = {"input_ids": [rng.randrange(3, 16) for _ in range(n)]}
                for key in MASKS:
                    row[key] = [rng.randrange(2) for _ in range(n)] if key in mode else [1] * n
                rows.append(row)
            if k == 4:
                rows[-1] = deepcopy(rows[0])
            yield rows, mode


def fixture(name, record, output):
    raw = (json.dumps(record, indent=2) + "\n").encode()
    if output:
        (output / (name + ".json")).write_bytes(raw)
    else:
        assert (EXAMPLES / (name + ".json")).read_bytes() == raw, name


def verify_lean(positive, negative):
    records = [*positive, *negative]
    proc = subprocess.run(
        [BIN, "--sft"], text=True, capture_output=True, timeout=30,
        input="".join(json.dumps(record) + "\n" for record in records),
    )
    reports = [json.loads(line) for line in proc.stdout.splitlines()]
    assert proc.returncode == 1 and len(reports) == len(records), proc.stderr
    for i, report in enumerate(reports):
        assert report["valid"] == (i < len(positive)), (i, report)
    print(f"Lean accepted {len(positive)} model runs and rejected {len(negative)} negative controls")


def test_all(output):
    values, positive = [], []
    with TemporaryDirectory() as directory:
        trainer = make_trainer(directory)
        src = json.loads((EXAMPLES / "source.json").read_text())
        rows = src["samples"]
        limit = src["max_length"]
        bins, pieces = pack(rows, limit)
        assert src["bins"] == bins
        hero, stats = verify(trainer, rows, bins, limit, pieces)
        assert stats["counts"] == [4, 3, 0] and abs(stats["unweighted"] - stats["mean"]) > 1e-5
        print("Reference window", json.dumps(stats, sort_keys=True))
        fixture("trl", hero, output)
        positive.append(hero)
        values.append(stats)
        negative = wrong_runs(trainer, rows, bins, limit, pieces)
        for name, record in negative.items():
            fixture(name, record, output)

        empty = [{**r, "assistant_masks": [0] * len(r["input_ids"])} for r in rows]
        bins, pieces = pack(empty, limit)
        record, stats = verify(trainer, empty, bins, limit, pieces)
        fixture("all-ignored", record, output)
        positive.append(record)
        values.append(stats)
        singletons = [
            {"input_ids": [i], "completion_mask": [1], "assistant_masks": [1]} for i in range(4)
        ]
        bins, pieces = pack(singletons, 2)
        record, stats = verify(trainer, singletons, bins, 2, pieces)
        assert record["batch"]["position_ids"] == [[0, 0, 0, 0]]
        assert record["trace"]["first_key"] == [0, 1, 2, 3]
        fixture("singletons", record, output)
        positive.append(record)
        values.append(stats)
        for random_rows, mode in random_batches():
            bins, pieces = pack(random_rows, 9, modes=mode)
            record, stats = verify(trainer, random_rows, bins, 9, pieces)
            positive.append(record)
            values.append(stats)

    data = json.loads((EXAMPLES / "conversations.json").read_text())
    with TemporaryDirectory() as directory:
        trainer, rows, bins, pieces = prepare_chat(directory, data, 14)
        record, stats = verify(trainer, rows, bins, 14, pieces, trainer.data_collator)
        assert stats["active"] == 4
        # A historical assistant reply belongs to the prompt.
        assert rows[0]["assistant_masks"][4] and not rows[0]["completion_mask"][4]
        assert record["batch"]["labels"][0][4] == -100
        fixture("chat", record, output)
        positive.append(record)
        values.append(stats)

    verify_lean(positive, negative.values())
    trained = [v for v in values if v["active"]]
    assert all(v["tensors"] == 21 for v in trained)
    print(f"{len(trained)} nonempty windows compared with per-row and per-bin gradients, "
          f"{len(values) - len(trained)} empty windows skipped")
    print("Max absolute differences", json.dumps({
        k: max(stats.get(k, 0) for stats in values)
        for k in ("logit", "loss", "gradient")
    }, sort_keys=True))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("tests need Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="write captures to a fresh directory instead of comparing")
    args = parser.parse_args()
    if args.write:
        args.write.mkdir()
    versions()
    torch.set_num_threads(1)
    test_all(args.write)
