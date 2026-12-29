"""Offline regression tests for the accumulation CLI, wire format and proofs."""

import copy
import json
from pathlib import Path
import subprocess
import tempfile

EXE = ".lake/build/bin/window"


def run(args, status=0):
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == status, (args, result.stdout, result.stderr)
    return result.stdout


def tests(tmp):
    path = tmp / "input.json"

    def check(record, status):
        path.write_text(record if isinstance(record, str) else json.dumps(record))
        return json.loads(run([EXE, path], status))

    for name, count, steps in [("ddp", 5, 2), ("tail", 2, 1), ("empty", 0, 2)]:
        source = Path(f"examples/{name}.json")
        assert json.loads(run([EXE, source])) == dict(
            global_count=count, world=2, update=count > 0, valid=True, steps=steps)
        proof = tmp / "WindowReplay.lean"
        code = run([EXE, "--emit-lean", source])
        proof.write_text(code)
        assert "Replay.equivalent" in run(["lake", "env", "lean", "-DwarningAsError=true", proof])
        proof.write_text(code.replace("globalCount := ", "globalCount := 9", 1))
        assert "decide" in run(["lake", "env", "lean", proof], 1)
        data = json.loads(source.read_text())
        bad = copy.deepcopy(data)
        bad["update"] = not bad["update"]
        assert check(bad, 1)["field"] == "update"
        bad = copy.deepcopy(data)
        bad["global_count"] += 1
        assert check(bad, 1)["field"] == "global_count"
        for i, micro in enumerate(data["micros"]):
            for key, value in micro.items():
                bad = copy.deepcopy(data)
                if isinstance(value, list):
                    new = value + [0]
                elif isinstance(value, bool):
                    new = not value
                else:
                    new = value + 1
                bad["micros"][i][key] = new
                report = check(bad, 1)
                assert report["field"] == key and report["micro"] == i

    assert json.loads(run([EXE, "examples/local-mean.json"], 1)) == dict(
        valid=False, error="mismatch", field="denominator", micro=0, expected=5, actual=12)
    run([EXE, "--emit-lean", "examples/local-mean.json"], 1)
    raw = Path("examples/ddp.json").read_text()
    data = json.loads(raw)
    for key, value in [("world", 0), ("accumulation", 0), ("start", 1), ("start", 6),
                       ("batches", data["batches"][:-1])]:
        assert check({**data, key: value}, 1)["error"] == "invalid_schedule"
    for bad in [raw.replace('"world": 2', '"world": 2.0'), {"extra": 1, **data},
                raw.replace('"world": 2', '"world": 2, "world": 2'),
                {**data, "world": -1}, {**data, "batches": [[[[1, True, 0]]]]}]:
        assert not check(bad, 2)["valid"]
    data["batches"][0][0][1][1] = True  # prompt accidentally contributes
    assert check(data, 1)["field"] == "global_count"
    data["batches"][0][0][2][1] = False  # same count, different targets
    assert check(data, 1)["field"] == "targets"
    print("Window fixtures, field mutations, kernel replays and tampering passed")


with tempfile.TemporaryDirectory() as directory:
    tests(Path(directory))
