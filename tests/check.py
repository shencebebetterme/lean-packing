"""Independent row-by-row oracle and CLI differential tests. Standard library only."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
BIN = ROOT / ".lake/build/bin/packing"


def record(samples):
    """Enumerate the ideal per-sample computation before concatenation."""
    points = [(s, p) for s, row in enumerate(samples) for p in range(len(row))]
    count = len(points)
    first = {s: points.index((s, 0)) for s in range(len(samples))}
    offsets = [*first.values(), count]
    maximum = max(map(len, samples))
    tokens = [samples[s][p] for s, p in points]
    labels = [-100 if p == 0 else samples[s][p] for s, p in points]
    targets = [samples[s][p + 1] if p + 1 < len(samples[s]) else -100 for s, p in points]
    starts = []
    for q, (s, p) in enumerate(points):
        # Check exact support, including every negative key-query pair.
        visible = [j for j, (r, u) in enumerate(points) if s == r and u <= p]
        assert visible == list(range(first[s], q + 1))
        assert tokens[first[s]:q + 1] == samples[s][:p + 1]
        starts.append(visible[0])
    return {
        "samples": samples,
        "batch": {
            "input_ids": [tokens], "labels": [labels],
            "position_ids": [[p for _, p in points]], "seq_idx": [[s for s, _ in points]],
            "cu_seq_lens_q": offsets, "cu_seq_lens_k": offsets.copy(),
            "max_length_q": maximum, "max_length_k": maximum,
        },
        "trace": {"causal": True, "first_key": starts, "shifted_labels": targets},
    }


def run(*args, code=0, stdin=None):
    result = subprocess.run(
        [BIN, *args], text=True, input=stdin, capture_output=True, cwd=ROOT, timeout=30,
    )
    assert result.returncode == code, (args, result.returncode, result.stdout[:400], result.stderr[:400])
    return result


def lines(cases, code):
    text = "".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in cases)
    result = run(code=code, stdin=text)
    reports = [json.loads(x) for x in result.stdout.splitlines()]
    assert len(reports) == len(cases)
    return reports


def expected(t):
    n = len(t["batch"]["input_ids"][0])
    m = len(t["samples"])
    return dict(
        cu_seqlens=t["batch"]["cu_seq_lens_q"], valid=True,
        samples=m, tokens=n, supervised=n - m, empty_loss=n == m,
    )


def all_shapes():
    records = []
    for n in range(1, 10):
        for mask in range(1 << (n - 1)):
            samples = [[]]
            for i in range(n):
                if i and mask & (1 << (i - 1)):
                    samples.append([])
                samples[-1].append((mask + i * i) % 4)
            records.append(record(samples))
    for t, report in zip(records, lines(records, 0)):
        assert report == expected(t), (t, report)

    altered = []
    fields = []
    for case_no, ref in enumerate(records):
        for group in ("batch", "trace"):
            for field, value in ref[group].items():
                case = deepcopy(ref)
                index = None
                if isinstance(value, list):
                    dest = case[group][field]
                    if isinstance(dest[0], list):
                        dest = dest[0]
                    index = case_no % len(dest)
                    dest[index] += 1
                else:
                    case[group][field] = not value if isinstance(value, bool) else value + 1
                fields.append((f"{group}.{field}", index))
                altered.append(case)
    for (name, index), report in zip(fields, lines(altered, 1)):
        assert report["valid"] is False and report["error"] == "mismatch", report
        assert report["field"] == name and report.get("index") == index, (name, index, report)
    print(f"{len(records)} ordered partitions through 9 tokens and {len(altered)} field mutations passed")


def examples():
    ref = record(json.loads((EXAMPLES / "samples.json").read_text())["samples"])
    assert ref == json.loads((EXAMPLES / "transformers.json").read_text())
    assert ref == json.loads(run("--plan", EXAMPLES / "samples.json").stdout)
    assert json.loads(run(EXAMPLES / "transformers.json").stdout) == expected(ref)
    for stem, field, index in [
        ("leaky-attention", "trace.first_key", 3),
        ("unmasked-boundary", "batch.labels", 3),
        ("unshifted-loss", "trace.shifted_labels", 0),
    ]:
        path = EXAMPLES / (stem + ".json")
        report = json.loads(run(path, code=1).stdout)
        assert report["field"] == field and report["index"] == index, report
        assert run("--emit-lean", path, code=1).stdout == ""

    merged = record([[11, 12, 13, 21], [31, 32]])
    merged["samples"] = ref["samples"]
    assert lines([merged], 1)[0]["field"] == "batch.cu_seq_lens_q"
    return ref


def malformed(ref):
    def delete(path):
        x = deepcopy(ref)
        del x[path[0]][path[1]]
        return x

    bad = [
        {}, [], "[] extra", "{", "null", {"samples": [[11]]}, {**ref, "extra": 0},
        delete(("batch", "seq_idx")), delete(("trace", "first_key")),
        {**ref, "samples": [11]}, {**ref, "samples": [[-1]]}, {**ref, "samples": [[True]]},
        {**ref, "samples": [["11"]]}, {**ref, "samples": [[1.0]]},
        {**ref, "samples": [[10**20]]}, {**ref, "samples": [[[[0]]]]},
        {**ref, "batch": {**ref["batch"], "labels": []}},
        {**ref, "batch": {**ref["batch"], "position_ids": [[0], [0]]}},
        {**ref, "trace": {**ref["trace"], "causal": 1}},
        {**ref, "trace": {**ref["trace"], "fixture": True}},
        json.dumps(ref).replace('"samples":', '"samples": [], "samples":', 1),
        json.dumps(ref).replace('"causal":', '"causal": false, "causal":', 1),
        json.dumps(ref).replace("11", "11e0", 1),
    ]
    for report in lines(bad, 2):
        assert report["valid"] is False and report["error"] == "input", report

    invalid = [([], "empty_batch"), ([[], [3]], "empty_sample"), ([[1 << 63]], "id_exceeds_int64")]
    for xs, reason in invalid:
        assert lines([{**ref, "samples": xs}], 1)[0]["error"] == reason
    missing = deepcopy(ref)
    missing["batch"]["labels"][0].pop()
    extra = deepcopy(ref)
    extra["trace"]["first_key"].append(0)
    reports = lines([ref, missing, extra, "{}"], 2)
    assert reports[0]["valid"] and [r["error"] for r in reports[1:]] == ["length", "length", "input"]
    assert run(stdin="\n", code=2).stdout == ""
    run("--unknown", code=2)
    print(f"{len(bad)} malformed inputs, invalid samples, lengths and mixed JSON lines passed")


def roundtrips():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "input.json"
        for rows in [
            [[(1 << 63) - 1, 0]], [[11], [11]], [[i] for i in range(64)],
            [list(range(65))], [list(range(4096)), [7], [1, 2, 3]],
        ]:
            path.write_text(json.dumps({"samples": rows}))
            planned = run("--plan", path).stdout
            path.write_text(planned)
            report = json.loads(run(path).stdout)
            assert report == expected(json.loads(planned))
            if report["tokens"] <= 64:
                assert "packing_equivalence accepted" in run("--emit-lean", path).stdout
            else:
                assert run("--emit-lean", path, code=2).stdout == ""
        for rows in [[], [[]], [[1 << 63]]]:
            path.write_text(json.dumps({"samples": rows}))
            assert not json.loads(run("--plan", path, code=1).stdout)["valid"]
        path.write_text('{"samples": [[1]], "samples": [[2]]}')
        run("--plan", path, code=2)
    print("CLI round trips, signed-ID and replay boundaries passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("tests need Python assertions")
    malformed(examples())
    all_shapes()
    roundtrips()
