#!/usr/bin/env python3
"""Check one DynamicCache observation against its independent uncached runs.

Issue and verify use the exact same local generator. Only its regenerated
numeric Lean source reaches the kernel, including for a recorded refusal.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INPUT_LIMIT = 256 * 1024
PROOF_LIMIT = 1024 * 1024
MAX_LIST = 64
MAX_NODES = 8192

# Constructor order in Packing/KV.lean. Only typed numbers, options, lists
# and structures are interpolated. JSON strings never enter a Lean term.
N, Z, PARENT = "index", "word", "parent"
CELL = [dict(key=[Z], value=[Z])]
STEP = dict(token=N, kv=CELL, logits=[Z])
SOURCE = dict(prompt=N, steps=[STEP])
QUERY = dict(token=N, position=N, slot=N, reads=[[N]], logits=[Z])
ROW = dict(request=N, parent=PARENT, queries=[QUERY], cache=[CELL])
GATHER = dict(key=[[N]], value=[[N]])
FRAME = dict(width=N, rows=[ROW], gathers=[GATHER])
TRACE = dict(layers=N, headDim=N, vocab=N, requests=[SOURCE], frames=[FRAME])


def read(path, limit):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"file exceeds {limit} bytes")
    return raw


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def integer(text):
    if len(text) > 11:
        raise ValueError("oversized integer")
    return int(text)


def reject_number(_):
    raise ValueError("expected plain integer literals")


def load(raw):
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_int=integer,
                       parse_float=reject_number, parse_constant=reject_number)
    nodes = 0

    def term(schema, x):
        nonlocal nodes
        nodes += 1
        if nodes > MAX_NODES:
            raise ValueError("trace too large")
        if isinstance(schema, dict):
            if type(x) is not dict or x.keys() != schema.keys():
                raise ValueError(f"expected exactly {', '.join(schema)}")
            return "⟨" + ", ".join(term(spec, x[name]) for name, spec in schema.items()) + "⟩"
        if isinstance(schema, list):
            if type(x) is not list or len(x) > MAX_LIST:
                raise ValueError(f"expected list of at most {MAX_LIST} elements")
            return "[" + ", ".join(term(schema[0], item) for item in x) + "]"
        if schema == PARENT and x is None:
            return "none"
        if type(x) is not int:
            raise ValueError("expected an integer")
        if schema == Z:
            if not -(2**31) <= x < 2**31:
                raise ValueError("measurement outside int32")
        elif not 0 <= x <= MAX_LIST:
            raise ValueError(f"index or dimension outside 0..{MAX_LIST}")
        return ("some " if schema == PARENT else "") + str(x)

    return value, term(TRACE, value)


class InvalidShape(Exception):
    pass


def gather_failure(t):
    """Called after shape checks. Reconstruct routes from request IDs, independent of row.parent."""
    previous = []
    for turn, frame in enumerate(t["frames"]):
        order = [r["request"] for r in frame["rows"]]
        calls = [] if turn == 0 else [[previous.index(i) for i in order]]
        operations = frame["gathers"]
        if len(operations) != t["layers"]:
            return dict(error="gather_layers", first=dict(frame=turn, layer=min(len(operations), t["layers"]),
                                                         actual=len(operations), expected=t["layers"]))
        for layer, pair in enumerate(operations):
            for field in ("key", "value"):
                if pair[field] != calls:
                    return dict(error="layer_gather", first=dict(frame=turn, layer=layer, field=field,
                                                                actual=pair[field], expected=calls))
        previous = order
    return {}


def diagnose(t):
    """Give the first local failure, counting logits across the whole run.

    The kernel independently checks the chosen Boolean verdict. Misclassified
    inputs would fail proof construction and return a tool error.
    """
    sources, frames = t["requests"], t["frames"]
    depth, dim, vocab = t["layers"], t["headDim"], t["vocab"]
    stats = dict(requests=len(sources), frames=len(frames), layers=depth, queries=0,
                 cache_words=0, logits=0, logit_changes=0, greedy_changes=0)
    first_error = {}
    divergent = {}

    def require(ok, error, **where):
        if not ok:
            raise InvalidShape(dict(error=error, first=where))

    def fault(error, **where):
        if not first_error:
            first_error.update(error=error, first=where)

    def shaped(c):
        return len(c) == depth and all(len(kv[k]) == dim for kv in c for k in ("key", "value"))

    def compare(actual, expected, error, **where):
        if actual == expected:
            return
        for layer, (found, wanted) in enumerate(zip(actual, expected, strict=True)):
            for field in ("key", "value"):
                for channel, (x, y) in enumerate(zip(found[field], wanted[field], strict=True)):
                    if x != y:
                        return fault(error, **where, layer=layer, field=field, channel=channel,
                                     actual=x, expected=y)

    require(depth and dim and vocab and sources and frames, "empty_trace")
    pads = []
    for i, s in enumerate(sources):
        require(0 < s["prompt"] <= min(len(s["steps"]), frames[0]["width"]), "prompt", request=i)
        pads.append(frames[0]["width"] - s["prompt"])
        for p, step in enumerate(s["steps"]):
            require(step["token"] < vocab and len(step["logits"]) == vocab and shaped(step["kv"]),
                    "source_shape", request=i, position=p)
    stats["greedy_reference"] = all(
        s["steps"][p + 1]["token"] == step["logits"].index(max(step["logits"]))
        for s in sources for p, step in enumerate(s["steps"][:-1]) if p + 1 >= s["prompt"])
    past, previous = 0, []
    for turn, frame in enumerate(frames):
        width, rows = frame["width"], frame["rows"]
        stop = past + width
        require(width and rows, "empty_frame", frame=turn)
        active = [i for i, s in enumerate(sources) if past < pads[i] + len(s["steps"])]
        require(sorted(r["request"] for r in rows) == active, "active_requests", frame=turn)
        for row, r in enumerate(rows):
            i, queries, cache = r["request"], r["queries"], r["cache"]
            here = dict(frame=turn, row=row, request=i)
            pad, steps = pads[i], sources[i]["steps"]
            start = max(pad, past)
            require(start < stop <= pad + len(steps), "chunk_width", **here)
            require(len(cache) == stop and all(map(shaped, cache)), "cache_shape", **here)
            require(len(queries) == stop - start, "query_count", **here)
            parent = [a["request"] for a in previous].index(i) if turn else None
            if r["parent"] != parent:
                fault("gather_index", **here, actual=r["parent"], expected=parent)
            stats["cache_words"] += len(cache) * depth * dim * 2
            # Prefer a mismatch visible at a real query over a masked pad.
            if turn:
                old = previous[parent]["cache"]
                for slot in [*range(pad, past), *range(pad)]:
                    compare(cache[slot], old[slot], "cache_history", **here, slot=slot)
            for slot, q in enumerate(queries, start):
                p = slot - pad
                step = steps[p]
                for key, expected in [("token", step["token"]), ("position", p), ("slot", slot)]:
                    if q[key] != expected:
                        fault(key, **here, query=p, actual=q[key], expected=expected)
                allowed = list(range(pad, slot + 1))
                require(len(q["reads"]) == depth, "mask_layers", **here, query=p)
                for layer, indices in enumerate(q["reads"]):
                    if indices != allowed:
                        fault("attention_support", **here, query=p, layer=layer,
                              actual=indices, expected=allowed)
                compare(cache[slot], step["kv"], "new_projection", **here, slot=slot)
                actual, expected = q["logits"], step["logits"]
                require(len(actual) == vocab, "logit_width", **here, query=p)
                if q["token"] != step["token"] or q["position"] != p or actual != expected:
                    divergent.setdefault("divergent_request", i)
                stats["queries"] += 1
                stats["logits"] += vocab
                stats["greedy_changes"] += actual.index(max(actual)) != expected.index(max(expected))
                for token, (x, y) in enumerate(zip(actual, expected, strict=True)):
                    if x != y:
                        fault("logit", **here, query=p, token=token, actual=x, expected=y)
                        stats["logit_changes"] += 1
        previous, past = rows, stop
    require(all(past >= pads[i] + len(s["steps"]) for i, s in enumerate(sources)), "incomplete")
    # Retain the original visible fault (e.g. cache_history) when the
    # operation and the tensors disagree. Equal tensors can still fail.
    failure = first_error or gather_failure(t)
    return dict(valid=not failure, **stats, **failure, **divergent)


def gather_refusal(problem):
    """Pin the observed call vectors as well as the semantic refusal."""
    where = problem["first"]
    turn, layer = where["frame"], where["layer"]
    frame = f"sample.frames[{turn}]"
    claim = ""
    if problem["error"] == "layer_gather":
        field = where["field"]  # one of two fixed projection names
        claim += f"""

theorem observedGather : {frame}.gathers[{layer}].{field} = {where["actual"]} :=
  by decide +kernel

theorem plannedGather : (Packing.KV.expectedGather sample {turn} {frame}).{field} =
    {where["expected"]} := by decide +kernel"""
    return claim + f"""

theorem notRouted : ¬Packing.KV.Routed sample := by
  intro h
  exact absurd (h {turn} {frame} rfl {layer}) (by decide +kernel)"""


def certificate(header, sample, report, trace):
    claim = """theorem checked : Packing.KV.check sample = true := by decide +kernel

theorem result : ∀ i s, sample.requests[i]? = some s →
    Packing.KV.stream sample i = Packing.KV.independent sample.layers s :=
  Packing.KV.decode_equivalence checked

theorem routed : Packing.KV.Routed sample := Packing.KV.routed checked

theorem origins : Packing.KV.Origins sample := Packing.KV.origins checked""" if report["valid"] else (
        "theorem rejected : Packing.KV.check sample = false := by decide +kernel")
    if "logits" in report:
        problem = gather_failure(trace)
        if problem:
            claim += gather_refusal(problem)
            if report.get("error") in ("gather_layers", "layer_gather"):
                claim += """

theorem sameEvents : sample.requests.zipIdx.all (fun (s, i) =>
    decide (Packing.KV.stream sample i = Packing.KV.independent sample.layers s)) = true :=
  by decide +kernel"""
        fields = ("requests", "frames", "layers", "queries", "cache_words",
                  "logits", "logit_changes", "greedy_changes")
        metrics = ", ".join(str(report[k]) for k in fields)
        claim += f"""

theorem measured : Packing.KV.measure sample = some ⟨{metrics}⟩ :=
  by decide +kernel

theorem reference : Packing.KV.greedySource sample = {str(report["greedy_reference"]).lower()} :=
  by decide +kernel"""
        if report["valid"] and report["greedy_reference"]:
            claim += """

theorem generated : Packing.KV.GreedyRun sample :=
  Packing.KV.greedy_decode checked reference"""
    if "divergent_request" in report:
        i = report["divergent_request"]
        claim += f"""

theorem discrepancy : Packing.KV.stream sample {i} ≠
    Packing.KV.independent sample.layers sample.requests[{i}] :=
  by decide +kernel"""
    return header + f"""import Packing.KV

namespace KVReplay
set_option maxRecDepth 64000
set_option maxHeartbeats 16000000

def sample : Packing.KV.Trace := {sample}

{claim}

end KVReplay
""".encode("utf-8")


def replay(source):
    with tempfile.TemporaryDirectory(prefix="kv-replay-") as tmp:
        fresh = Path(tmp) / "Replay.lean"
        fresh.write_bytes(source)
        checked = subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000",
                                  "-DwarningAsError=true", str(fresh)],
                                 cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, timeout=180)
        if checked.returncode:
            sys.stderr.buffer.write((checked.stdout + checked.stderr)[-2048:])
            raise ValueError("kernel replay failed")


def run(args):
    raw = read(args.input, INPUT_LIMIT)
    header = f"-- input SHA256 {hashlib.sha256(raw).hexdigest()}\n".encode("ascii")
    if args.verify:
        with args.verify.open("rb") as stream:
            supplied = stream.read(PROOF_LIMIT + 1)
        if not supplied.startswith(header):
            raise ValueError("certificate mismatch")
    trace, term = load(raw)
    try:
        report = diagnose(trace)
    except InvalidShape as exc:
        report = dict(valid=False, **exc.args[0])
    proof = certificate(header, term, report, trace)
    if args.verify and supplied != proof:
        raise ValueError("certificate mismatch")
    replay(proof)
    if args.write:
        # Refuse to replace an existing input, symlink or proof.
        with args.write.open("xb") as stream:
            stream.write(proof)
    return (0 if report["valid"] else 1), report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    proof = parser.add_mutually_exclusive_group()
    proof.add_argument("--write", metavar="NEW.lean", type=Path)
    proof.add_argument("--verify", metavar="PROOF.lean", type=Path)
    try:
        status, report = run(parser.parse_args())
    except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired) as exc:
        status, report = 2, dict(error=str(exc))
    print(json.dumps(report, sort_keys=True))
    return status


if __name__ == "__main__":
    sys.exit(main())
