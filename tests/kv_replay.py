"""Offline kernel and adapter regressions for the DynamicCache path."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "examples/kv"
CHECKER = ROOT / "scripts/kv.py"
sys.path.insert(0, str(CHECKER.parent))
import kv

CASES = {
    "swap": (10, 352, 0, None),
    "compact": (8, 400, 0, None),
    "stale": (10, 352, 40, "cache_history"),
    "hole": (10, 352, 22, "attention_support"),
    "positions": (10, 352, 0, "position"),
}


def cli(status, *args):
    p = subprocess.run([sys.executable, "-S", CHECKER, *args], capture_output=True, timeout=200)
    assert p.returncode == status, (args, p.returncode, p.stdout[:400], p.stderr[:500])
    return json.loads(p.stdout)


def mismatch(trace, proof):
    assert cli(2, trace, "--verify", proof) == {"error": "certificate mismatch"}


def fixtures(tmp):
    # Only freshly generated numeric certificates enter this local kernel test.
    script = ["import Packing.KV"]
    for name, (queries, words, changes, error) in CASES.items():
        path = CAPTURES / f"{name}.json"
        proof = tmp / f"{name}.lean"
        status = int(error is not None)
        result = cli(status, path, "--write", proof)
        source = proof.read_text()
        assert hashlib.sha256(path.read_bytes()).hexdigest() in source
        assert "theorem measured" in source
        assert ("theorem rejected" if status else "Packing.KV.decode_equivalence checked") in source
        assert result["greedy_reference"]
        assert ("theorem discrepancy" if status else "theorem generated") in source
        assert result.get("error") == error and result["valid"] is (error is None)
        assert result["queries"] == queries and result["logits"] == 8 * queries
        assert result["logit_changes"] == changes and result["greedy_changes"] == 0
        assert result["cache_words"] == words
        moved = tmp / "copy.json"
        moved.write_bytes(path.read_bytes())
        assert cli(status, moved, "--verify", proof) == result
        assert proof.read_text() == source
        script += [f"namespace {name.title()}", source.replace("import Packing.KV", ""),
                   f"end {name.title()}"]
        if name in ("swap", "compact", "stale"):
            moved.write_bytes(path.read_bytes() + b"\n")
            alternate = tmp / "newline.lean"
            mismatch(moved, proof)
            assert cli(status, moved, "--write", alternate) == result
            mismatch(path, alternate)
            alternate.unlink()
    assert cli(1, CAPTURES / "stale.json")["first"] == dict(
        actual=-288, channel=0, expected=-863, field="key", frame=1, layer=1,
        request=1, row=0, slot=1)
    for original in CASES:
        for other in CASES:
            if other != original:
                mismatch(CAPTURES / f"{original}.json", tmp / f"{other}.lean")
    script.append((ROOT / "tests/kv_controls.lean.in").read_text())
    module = tmp / "Controls.lean"
    module.write_text("\n".join(script))
    subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true", module],
                   cwd=ROOT, check=True, timeout=180)
    print("KV replay passed both CPU observations, three signed refusals, rescheduling and a future-key edit.")


def tampering(tmp):
    marker = tmp / "executed"
    injected = f'\n#eval IO.FS.writeFile "{marker}" "bad"\n'.encode("utf-8")
    for name in ["swap", "stale"]:
        raw = (tmp / f"{name}.lean").read_bytes()
        altered = tmp / "untrusted.lean"
        for data in [raw[:-1], raw + injected, injected]:
            altered.write_bytes(data)
            mismatch(CAPTURES / f"{name}.json", altered)
            assert not marker.exists() and altered.read_bytes() == data
    path = tmp / "input.json"
    path.write_bytes((CAPTURES / "swap.json").read_bytes())
    before = path.read_bytes()
    cli(2, path, "--write", path)
    assert path.read_bytes() == before


def changes(x):
    """One scalar at a time, including references, masks and padding history."""
    keys = x if isinstance(x, dict) else range(len(x))
    for k in keys:
        a = x[k]
        if isinstance(a, (dict, list)):
            for path in changes(a):
                yield (k, *path)
        else:
            x[k] = 0 if a is None else a + 1
            yield (k,)
            x[k] = a


def perturbations():
    count = 0
    for name in ("swap", "compact"):
        t = json.loads((CAPTURES / f"{name}.json").read_bytes())
        for path in changes(t):
            try:
                assert not kv.diagnose(t)["valid"], (name, path)
            except kv.InvalidShape:
                pass
            count += 1
        assert kv.diagnose(t)["valid"]
    print(f"Python diagnostics rejected {count} single-scalar changes across the two accepted observations.")


def semantic(tmp):
    # Test a fresh small instance with an int32 boundary and a tied maximum.
    cell = [dict(key=[-(2**31)], value=[2**31 - 1])]
    q = dict(token=0, position=0, slot=0, reads=[[0]], logits=[-1, -1])
    s = dict(token=0, kv=cell, logits=[-1, -1])
    row = dict(request=0, parent=None, queries=[q], cache=[cell])
    t = dict(layers=1, headDim=1, vocab=2, requests=[dict(prompt=1, steps=[s])],
             frames=[dict(width=1, rows=[row])])
    path = tmp / "tiny.json"
    path.write_text(json.dumps(t))
    assert cli(0, path)["queries"] == 1

    # On a teacher-forced second token the general cache contract holds
    # but the greedy corollary does not apply (index 0 wins this tie).
    follow = dict(q, token=1, position=1, slot=1, reads=[[0, 1]])
    t["frames"].append(dict(width=1, rows=[dict(request=0, parent=0, cache=[cell, cell], queries=[follow])]))
    t["requests"][0]["steps"].append(dict(s, token=1))
    path.write_text(json.dumps(t))
    proof = tmp / "forced.lean"
    assert not cli(0, path, "--write", proof)["greedy_reference"]
    assert "theorem generated" not in proof.read_text()

    # Exercise the kernel on a representative from every major failure class.
    good = json.loads((CAPTURES / "swap.json").read_bytes())
    for change, label in [
        (lambda t, r, q: t["requests"][0].update(prompt=0), "prompt"),
        (lambda t, r, q: t["frames"].pop(), "incomplete"),
        (lambda t, r, q: r.update(request=0), "active_requests"),
        (lambda t, r, q: r.update(parent=0), "gather_index"),
        (lambda t, r, q: r["cache"].pop(), "cache_shape"),
        (lambda t, r, q: r["cache"][0][0]["key"].reverse(), "cache_history"),
        (lambda t, r, q: r["cache"][4][1]["value"].reverse(), "new_projection"),
        (lambda t, r, q: q.update(token=0), "token"),
        (lambda t, r, q: q.update(slot=2), "slot"),
        (lambda t, r, q: q["reads"][0].append(4), "attention_support"),
        (lambda t, r, q: q["reads"][1].pop(1), "attention_support"),
        (lambda t, r, q: q["logits"].pop(), "logit_width"),
        (lambda t, r, q: q["logits"].reverse(), "logit"),
    ]:
        data = deepcopy(good)
        r = data["frames"][1]["rows"][0]
        change(data, r, r["queries"][0])
        path.write_text(json.dumps(data))
        report = cli(1, path)
        assert report["error"] == label, (report, label)


def malformed(tmp):
    good = (CAPTURES / "swap.json").read_bytes()
    path = tmp / "bad.json"
    unusable = tmp / "no-proof.lean"
    for raw in [
        b"\xff", b"[]", good + b"0", good[:-2], b" " * (kv.INPUT_LIMIT + 1),
        b'{"layers":2,' + good[1:], b'{"extra":0,' + good[1:],
        good.replace(b'"parent":null', b'"parent":false', 1),
        good.replace(b'"logits":[', b'"logits":[2147483648,', 1),
        good.replace(b'"steps":[', b'"steps":[' + b'0,' * 65, 1),
        *(good.replace(b'"layers":2', b'"layers":' + bad, 1)
          for bad in [b"false", b"null", b"-1", b"65", b"2.0", b"2e0", b"NaN",
                      b"Infinity", b"9" * 10000, b'"#eval 0"']),
    ]:
        path.write_bytes(raw)
        assert "error" in cli(2, path, "--write", unusable)
        assert not unusable.exists()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        fixtures(tmp)
        tampering(tmp)
        perturbations()
        semantic(tmp)
        malformed(tmp)
    print("KV malformed inputs, altered proofs and typed counterexamples failed closed.")
