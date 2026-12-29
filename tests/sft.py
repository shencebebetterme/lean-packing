"""Exhaustive small SFT masks, bin witnesses and joined-window regressions."""

from copy import deepcopy
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".lake/build/bin/packing"
WINDOW = ROOT / ".lake/build/bin/window"
DATA = ROOT / "examples/sft"


def run(*args, code=0, data=None):
    proc = subprocess.run(args, text=True, input=data, capture_output=True, timeout=45)
    assert proc.returncode == code, (args, proc.returncode, proc.stderr[:300], proc.stdout[:300])
    return proc.stdout


def lines(cases, code=0, mode="--sft"):
    raw = "".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in cases)
    replies = run(BIN, mode, code=code, data=raw).splitlines()
    assert len(replies) == len(cases)
    return [json.loads(line) for line in replies]


def load(name):
    return json.loads((DATA / (name + ".json")).read_text())


def row(ids, completion, assistant):
    return {
        "input_ids": ids, "completion_mask": list(completion), "assistant_masks": list(assistant),
    }


def oracle(src):
    """Score each independent successor before packing, with no global label shift."""
    ids, labels, position, first, shifted, order, counts, cuts = [], [], [], [], [], [], [], [0]
    for b in src["bins"]:
        n = 0
        for i in b:
            order.append(i)
            x = src["samples"][i]
            tokens = x["input_ids"]
            size = len(tokens)
            targets = [
                tokens[j] if x["completion_mask"][j] and x["assistant_masks"][j] else -100
                for j in range(1, size)
            ]
            n += sum(y != -100 for y in targets)
            labels.extend([-100, *targets])
            shifted.extend([*targets, -100])
            first.extend([len(ids)] * size)
            ids.extend(tokens)
            position.extend(range(size))
            cuts.append(len(ids))
        counts.append(n)
    total = sum(counts)
    batch = {"input_ids": [ids], "position_ids": [position], "labels": [labels]}
    trace = {
        "first_key": first, "shifted_labels": shifted, "num_items_in_batch": total,
        "skip_backward": total == 0,
    }
    report = {
        "valid": True, "samples": len(order), "tokens": len(ids), "supervised": total,
        "empty_loss": total == 0, "order": order, "cu_seqlens": cuts, "bin_supervised": counts,
    }
    return {**src, "batch": batch, "trace": trace}, report


def groups(values, mask):
    result = [[]]
    for i, v in enumerate(values):
        if i and (mask >> (i - 1)) & 1:
            result.append([])
        result[-1].append(v)
    return result


def sources():
    # Every ordered positive partition and every binary mask pair up to four tokens.
    for n in range(1, 5):
        for cuts in range(1 << (n - 1)):
            layout = groups(range(n), cuts)
            for bits in product([0, 1], repeat=2 * n):
                rows = [row(
                    [i % 3 for i in indices],
                    [bits[i] for i in indices], [bits[n + i] for i in indices],
                ) for indices in layout]
                yield dict(samples=rows, bins=[list(reversed(range(len(rows))))], max_length=n)
    # The first and last examples coincide, so equality of buffers cannot prove provenance.
    a = row([2, 3], [0, 1], [1, 1])
    rows = [a, row([0], [1], [1]), row([6, 6, 7], [1, 1, 0], [1, 0, 1]), a]
    for order in permutations(range(4)):
        for cuts in range(8):
            yield dict(samples=rows, bins=groups(order, cuts), max_length=8)


def exhaust():
    requests = list(sources())
    assert len(requests) == 2340 + 192
    mutations = 0
    for start in range(0, len(requests), 250):
        chunk = requests[start:start + 250]
        plans, expected = zip(*(oracle(x) for x in chunk), strict=True)
        assert lines(chunk, mode="--plan-sft") == list(plans)
        assert lines(plans) == list(expected)
        bad, fields = [], []
        for i, plan in enumerate(plans):
            for part in ("batch", "trace"):
                for key in plan[part]:
                    altered = deepcopy(plan)
                    value = altered[part][key]
                    if isinstance(value, list):
                        vector = value[0] if part == "batch" else value
                        vector[i % len(vector)] += 1
                    else:
                        altered[part][key] = not value if isinstance(value, bool) else value + 1
                    bad.append(altered)
                    fields.append(part + "." + key)
        for report, field in zip(lines(bad, 1), fields, strict=True):
            assert report["valid"] is False and report["field"] == field, report
        mutations += len(bad)
    print(f"SFT checked {len(requests)} mask and bin layouts and rejected {mutations} field mutations")


def invalid_sources():
    src = load("source")
    cases = {
        "empty_batch": {**src, "samples": []},
        "empty_sample": {**src, "samples": [row([], [], [])]},
        "invalid_max_length": {**src, "max_length": 0},
        "sample_too_long": {**src, "max_length": 5},
        "bin_overflow": {**src, "max_length": 7},
        "unknown_sample": {**src, "bins": [[1, 5]]},
        "missing_sample": {**src, "bins": src["bins"][:2]},
        "duplicate_sample": {**src, "bins": [[2, 2]]},
        "empty_bin": {**src, "bins": [[], *src["bins"]]},
        "mask_length": {**src, "samples": [row([3, 4], [1], [1, 1])]},
        "mask_not_binary": {**src, "samples": [row([3, 4], [1, 1], [0, 2])]},
        "id_exceeds_int64": {**src, "samples": [row([2**63], [1], [1])]},
    }
    reports = lines(list(cases.values()), 1, "--plan-sft")
    assert [r["error"] for r in reports] == list(cases)
    bad = []
    for field in ("samples", "bins", "max_length"):
        bad.append({k: v for k, v in src.items() if k != field})
    for wrong in (True, -1, 1.0, "1", None):
        bad.append({**src, "samples": [row([1], [wrong], [1])]})
    bad.extend([
        {**src, "bins": [-1]},
        {**src, "samples": [{"input_ids": [1]}]},
        {**src, "extra": None},
        json.dumps(src).replace('"completion_mask":', '"completion_mask": [], "completion_mask":', 1),
    ])
    assert all(r["error"] == "input" for r in lines(bad, 2, "--plan-sft"))
    valid = load("trl")
    malformed = [src, {**valid, "batch": {**valid["batch"], "labels": []}},
                 {**valid, "trace": {**valid["trace"], "skip_backward": 0}},
                 json.dumps(valid).replace('"labels":', '"labels": [], "labels":', 1)]
    assert all(r["error"] == "input" for r in lines(malformed, 2))
    mixed = lines([valid, load("all-ones"), "[]"], 2)
    assert [r["valid"] for r in mixed] == [True, False, False]
    print(f"SFT rejected {len(cases)} invalid sources and {len(bad) + len(malformed)} malformed records")


def examples():
    assert json.loads(run(BIN, "--plan-sft", DATA / "source.json")) == load("trl")
    for name in ("trl", "all-ignored", "singletons", "chat", "llama-batch"):
        record = load(name)
        ref, report = oracle({k: record[k] for k in ("samples", "bins", "max_length")})
        assert record == ref
        assert json.loads(run(BIN, "--sft", DATA / (name + ".json"))) == report
    for name, field, index, sample in (
        ("all-ones", "trace.first_key", 6, 4),
        ("missed-boundary", "batch.labels", 6, 4),
        ("missing-lengths", "batch.position_ids", 6, 4),
        ("prompt-leak", "batch.labels", 9, 3),
        ("missing-assistant", "batch.labels", 3, 1),
        ("mask-offset", "batch.labels", 5, 1),
        ("dense-count", "trace.num_items_in_batch", None, None),
    ):
        report = lines([load(name)], 1)[0]
        assert (report["field"], report.get("index"), report.get("sample")) == (field, index, sample)
    assert lines([load("truncated")], 1)[0]["error"] == "sample_too_long"
    assert run(BIN, "--emit-sft-lean", DATA / "dense-count.json", code=1) == ""


def tail_window(source, world):
    """Build a final partial window independently of the captured batch."""
    bins = source["bins"]
    steps = len(bins) // world
    assert steps * world == len(bins)
    start = 2 * (steps + 1)
    rows = [
        [[token, bool(c and a)] for token, c, a in zip(
            row["input_ids"], row["completion_mask"], row["assistant_masks"], strict=True,
        )] for row in source["samples"]
    ]
    batches = [[rows[i] for i in b] for b in bins]
    targets = [[
        y for row in batch for y in [*(x if keep else -100 for x, keep in row[1:]), -100]
    ] for batch in batches]
    counts = [sum(y != -100 for y in vector) for vector in targets]
    n = sum(counts)
    return {
        "world": world, "accumulation": steps + 1, "start": start, "total": start + steps,
        "batches": batches, "global_count": n, "update": bool(n),
        "micros": [
            {"step": start + i // world, "rank": i % world, "targets": ys, "count": counts[i],
             "numerator": world if n else 0, "denominator": n or 1,
             "sync": bool(n) and i // world == steps - 1}
            for i, ys in enumerate(targets)
        ],
    }


def join():
    batch, window = DATA / "llama-batch.json", DATA / "llama-window.json"
    result = json.loads(run(WINDOW, "--sft", batch, window))
    assert result == dict(valid=True, world=2, steps=2, global_count=9, update=True, bin_supervised=[2, 4, 3, 0])
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "window.json"
        record = load("llama-window")
        # A prompt-only token can change without changing a single target.
        record["batches"][0][0][0][0] += 1
        path.write_text(json.dumps(record))
        assert json.loads(run(WINDOW, path))["valid"]
        mismatch = json.loads(run(WINDOW, "--sft", batch, path, code=1))
        assert mismatch == dict(valid=False, error="source_mismatch", micro=0)
        assert run(WINDOW, "--emit-lean", "--sft", batch, path, code=1) == ""
        record["micros"][0]["denominator"] += 1
        path.write_text(json.dumps(record))
        assert json.loads(run(WINDOW, "--sft", batch, path, code=1))["field"] == "denominator"
        assert json.loads(run(WINDOW, "--sft", DATA / "all-ones.json", window, code=1))["error"] == "invalid_sft"
        for name in ("trl", "chat", "all-ignored", "singletons", "llama-batch"):
            src = load(name)
            for world in range(1, len(src["bins"]) + 1):
                if len(src["bins"]) % world:
                    continue
                record = tail_window(src, world)
                path.write_text(json.dumps(record))
                joined = json.loads(run(WINDOW, "--sft", DATA / (name + ".json"), path))
                assert joined == dict(
                    valid=True, world=world, steps=len(src["bins"]) // world,
                    global_count=src["trace"]["num_items_in_batch"],
                    update=not src["trace"]["skip_backward"],
                    bin_supervised=[m["count"] for m in record["micros"]],
                )
        for name in ("all-ignored", "llama-batch"):
            record = tail_window(load(name), 1)
            path.write_text(json.dumps(record))
            proof = Path(tmp) / "TailJoined.lean"
            proof.write_text(run(WINDOW, "--emit-lean", "--sft", DATA / (name + ".json"), path))
            assert "JoinedReplay.endToEnd" in run("lake", "env", "lean", "-DwarningAsError=true", proof)
    print("Joined SFT/DDP checker passed tail windows and rejected a changed prompt with identical targets")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("tests need Python assertions")
    invalid_sources()
    examples()
    join()
    exhaust()
