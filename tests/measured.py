"""Independent source oracle, gradient faults and byte-bound certificate tests."""

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ".lake/build/bin/window"
EXAMPLES = ROOT / "examples"
MEASURED = EXAMPLES / "measured"
VERIFY = (sys.executable, ROOT / "scripts/verify_window.py")
UNIT = 10**12
MASS = [64, 32, 16, 8, 4, 2, 1, 1]


def run(*args, code=0, cwd=ROOT):
    result = subprocess.run(args, cwd=cwd, capture_output=True, timeout=90)
    assert result.returncode == code, (args, result.returncode, result.stdout[:400], result.stderr[:400])
    return result.stdout


def load(name):
    return json.loads((MEASURED / f"{name}.json").read_bytes())


def oracle(batches, world, accumulation, start, total):
    # Score independent source pairs first, without using a flattened label
    # shift, stored observations, model code or the Lean planner.
    steps = min(accumulation, total - start)
    assert len(batches) == world * steps
    targets, grads, losses = [], [], []
    for batch in batches:
        grad = [0] * 64
        loss, ys = 0, []
        for row in batch:
            for (x, _), (y, keep) in zip(row, row[1:]):
                ys.append(y if keep else -100)
                if keep:
                    probs = MASS[x:] + MASS[:x]
                    loss += 8 - probs[y].bit_length()
                    for c, p in enumerate(probs):
                        grad[x * 8 + c] += p
                    grad[x * 8 + y] -= 128
            if row:
                ys.append(-100)
        targets.append(ys)
        losses.append(loss)
        grads.append(grad)
    counts = [sum(y >= 0 for y in ys) for ys in targets]
    n = sum(counts)
    outputs = []
    for loss, grad in zip(losses, grads, strict=True):
        if n == 0:
            outputs.append([])
            continue
        exact = [Fraction(loss * world, n)] + [Fraction(v * world, 128 * n) for v in grad]
        outputs.append([round(v * UNIT) for v in exact])
    single = [round(Fraction(sum(v), world)) for v in zip(*outputs, strict=True)]
    locals_, micros = [], []
    prefix = [[0] * 64 for _ in range(world)]
    for i, batch in enumerate(batches):
        rank, step = i % world, i // world
        sync = bool(n) and step + 1 == steps
        micros.append(dict(step=start + step, rank=rank, targets=targets[i], count=counts[i],
                           numerator=world if n else 0, denominator=n or 1, sync=sync))
        after = []
        if n:
            prefix[rank] = [a + b for a, b in zip(prefix[rank], outputs[i][1:], strict=True)]
            after = single[1:] if sync else prefix[rank]
        locals_.append(dict(
            input_ids=[x for row in batch for x, _ in row],
            labels=[x if j and keep else -100 for row in batch for j, (x, keep) in enumerate(row)],
            values=outputs[i], after_backward=after,
        ))
    window = dict(world=world, accumulation=accumulation, start=start, total=total, batches=batches,
                  global_count=n, update=bool(n), micros=micros)
    probe = dict(weight_bits=[8 - p.bit_length() for x in range(8) for p in MASS[x:] + MASS[:x]],
                 locals=locals_, single=single, ranks=[dict(rank=r, values=single) for r in range(world)])
    return dict(window=window, probe=probe)


def fixtures(tmp):
    for name in ("ddp", "empty", "tail"):
        record = load(name)
        assert record["window"] == json.loads((EXAMPLES / f"{name}.json").read_bytes())
        w = record["window"]
        assert record == oracle(*(w[k] for k in ("batches", "world", "accumulation", "start", "total")))
        path = MEASURED / f"{name}.json"
        result = json.loads(run(EXE, "--measured", path))
        assert result["valid"] and result["gradient_entries"] == (64 if w["update"] else 0)
        proof = tmp / f"Measured-{name}.lean"
        proof.write_bytes(run(EXE, "--emit-lean", "--measured", path))
        report = json.loads(run(*VERIFY, "--measured", "--certificate", proof, path, cwd=tmp))
        assert report == dict(valid=True, theorem="MeasuredReplay.measured", certificate_matched=True)
        if w["update"]:
            assert b"Measured.source_mean" in proof.read_bytes()
    wrong = load("bad-backward")
    good = load("ddp")
    assert wrong["window"] == good["window"]
    assert wrong["probe"]["single"] == good["probe"]["single"]
    for r, s in zip(wrong["probe"]["ranks"], good["probe"]["ranks"], strict=True):
        assert r["values"][0] == s["values"][0] == 4 * UNIT
        assert max(abs(a - b) for a, b in zip(r["values"], s["values"], strict=True)) == 99218750000
    assert json.loads(run(EXE, "--measured", MEASURED / "bad-backward.json", code=1)) == dict(
        valid=False, error="mismatch", field="locals.values", index=0, coordinate=17,
        actual=25000000000, expected_numerator=250000000000, denominator=5)
    assert json.loads(run(EXE, "--measured", MEASURED / "local-mean.json", code=1))["field"] == "denominator"
    for name in ("bad-backward", "local-mean"):
        assert run(EXE, "--emit-lean", "--measured", MEASURED / f"{name}.json", code=1) == b""
    print("Measured Gloo fixtures matched direct source-pair scores. Both real faults were rejected.")


def regressions(tmp):
    target = tmp / "evidence.json"

    def check(record, code=1, field=None):
        target.write_text(record if isinstance(record, str) else json.dumps(record))
        report = json.loads(run(EXE, "--measured", target, code=code))
        assert report["valid"] == (code == 0)
        if field:
            assert report["field"] == field, report
        return report

    source = load("ddp")
    for path in ((), ("window",), ("probe",), ("window", "micros", 0),
                 ("probe", "locals", 0), ("probe", "ranks", 1)):
        bad = deepcopy(source)
        obj = bad
        for key in path:
            obj = obj[key]
        for field in list(obj):
            value = obj.pop(field)
            check(bad, 2)
            obj[field] = value
        obj["extra"] = 0
        check(bad, 2)
    raw = json.dumps(source)
    for field in ("denominator", "weight_bits", "input_ids", "values", "rank", "single", "after_backward"):
        check(raw.replace(f'"{field}":', f'"{field}": 0, "{field}":', 1), 2)
    for token in ("true", "null", '"4000000000000"', "4e12", "4000000000000.0", "9" * 21):
        check(raw.replace("4000000000000", token, 1), 2)
    for field in ("locals", "ranks", "weight_bits", "single"):
        bad = deepcopy(source)
        bad["probe"][field].pop()
        check(bad)
    for field in ("values", "after_backward", "input_ids", "labels"):
        bad = deepcopy(source)
        bad["probe"]["locals"][0][field].pop()
        check(bad)
    bad = deepcopy(source)
    p = bad["probe"]
    p["ranks"][1]["rank"] = 0
    check(bad, field="ranks.rank")
    bad = deepcopy(source)
    bad["probe"]["weight_bits"][0] += 1
    check(bad, field="weight_bits")
    # Changing prompt inputs can leave all targets, counts and scaling unchanged.
    bad = deepcopy(source)
    bad["window"]["batches"][0][0][0][0] += 1
    check(bad, field="input_ids")
    bad = deepcopy(source)
    bad["window"]["batches"][0][0][1][0] = 7
    bad["probe"]["locals"][0]["input_ids"][1] = 7
    check(bad, field="locals.values")
    bad = deepcopy(source)
    bad["window"]["batches"][0][0][0][0] = 8
    bad["probe"]["locals"][0]["input_ids"][0] = 8
    check(bad, field="input_ids")
    bad = deepcopy(source)
    bad["probe"]["locals"][0]["labels"][1] = 2
    check(bad, field="labels")
    for idx in range(4):
        bad = deepcopy(source)
        bad["probe"]["locals"][idx]["after_backward"][-1] += 1
        check(bad, field="after_backward")
    for k in range(65):
        bad = deepcopy(source)
        p = bad["probe"]
        # Rotate across loss and all gradient coordinates in every output class.
        i = k % 4
        p["locals"][i]["values"][k] += 1
        assert check(bad, field="locals.values")["coordinate"] == k
        p["locals"][i]["values"][k] -= 1
        p["ranks"][i % 2]["values"][k] += 1
        assert check(bad, field="ranks.values")["coordinate"] == k
        p["single"][k] += 1
        p["ranks"][1 - i % 2]["values"][k] += 1
        # Even a jointly falsified reference and all rank results must fail.
        assert check(bad, field="single")["coordinate"] == k
    for key in ("values", "after_backward"):
        bad = load("empty")
        bad["probe"]["locals"][0][key] = [0] * (65 if key == "values" else 64)
        check(bad)
    bad = load("empty")
    bad["probe"]["single"] = [0] * 65
    check(bad, field="single.length")
    bad = load("tail")
    bad["window"]["micros"][1]["sync"] = False
    check(bad, field="sync")
    # A 3-step local prefix with a globally synchronized final step.
    steps = [[[[i % 8, False], [(i + 1) % 8, True]]] for i in range(8)]
    record = oracle(steps, 2, 6, 6, 10)
    check(record, 0)
    record["probe"]["locals"][4]["after_backward"] = record["probe"]["locals"][4]["values"][1:]
    check(record, field="after_backward")
    # A nonrepresentable exact third must fail rather than being rounded into a proof.
    check(oracle(steps[:3], 1, 3, 0, 3), field="locals.values")
    print("Rejected missing/duplicate fields, broken accumulation and mutations at all 65 coordinates.")


def certificates(tmp):
    expected = dict(valid=False, error="certificate_mismatch")
    input_file = tmp / "record with spaces.json"
    supplied = tmp / "Untrusted.lean"
    marker = tmp / "should-not-exist"
    for mode, src in (
        (["--measured"], MEASURED / "ddp.json"),
        ([], EXAMPLES / "tail.json"),
        (["--sft", EXAMPLES / "sft/llama-batch.json"], EXAMPLES / "sft/llama-window.json"),
    ):
        input_file.write_bytes(src.read_bytes())
        proof = run(EXE, "--emit-lean", *mode, input_file)
        supplied.write_bytes(proof)
        args = (*VERIFY, *mode, "--certificate", supplied, input_file)
        input_file.write_bytes(src.read_bytes() + b"\n")
        assert json.loads(run(*args, cwd=tmp, code=1)) == expected
        input_file.write_bytes(src.read_bytes())
        supplied.write_bytes(proof + f'\n#eval IO.FS.writeFile "{marker}" "unsafe"\n'.encode())
        assert json.loads(run(*args, cwd=tmp, code=1)) == expected
        assert not marker.exists()
        if mode == ["--measured"]:
            # Independently exercise kernel rejection of altered *generated* data.
            changed = proof.replace(b"6800000000000", b"6800000000001", 1)
            assert changed != proof
            generated = tmp / "Changed.lean"
            generated.write_bytes(changed)
            assert b"decide" in run("lake", "env", "lean", generated, code=1)
    modified_batch = tmp / "modified-batch.json"
    modified_batch.write_bytes((EXAMPLES / "sft/llama-batch.json").read_bytes() + b" ")
    supplied.write_bytes(proof)
    assert json.loads(run(*VERIFY, "--sft", modified_batch, "--certificate", supplied, input_file,
                          code=1, cwd=tmp)) == expected
    print("Verified raw input binding for all window modes and rejected inert, untrusted Lean text.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("tests need Python assertions")
    with TemporaryDirectory() as tmpdir:
        fixtures(Path(tmpdir))
        regressions(Path(tmpdir))
        certificates(Path(tmpdir))
