"""Additional CPU comparisons across 1–4 requests, including equal histories."""
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from capture_kv import make_model, observe


def schedules():
    for order in permutations(range(3)):
        for chunks in ([1, 1], [2]):
            plan = [(4, list(order))] + [(width, list(reversed(order))) for width in chunks]
            plan.append((1, [i for i in order if i != 1]))
            yield [[1, 2, 0], [3], [0, 5]], plan
    yield [[0]], [(1, [0])]
    yield [[7]] * 4, [(2, [0, 3, 2, 1]), (1, [3, 2, 1, 0]), (2, [2, 3]), (1, [3])]
    yield [[4, 5], [0, 5], [1, 6], [3, 1]], [
        (2, [3, 0, 1, 2]), (2, [0, 1, 2, 3]), (2, [1, 2]), (1, [2])]
    yield [[4, 5, 6, 7, 2, 3]], [(8, [0]), (3, [0]), (1, [0])]


def replay(path, data, status=0):
    path.write_text(json.dumps(data))
    result = subprocess.run([sys.executable, "-S", ROOT / "scripts/kv.py", path],
                            capture_output=True, timeout=200)
    assert result.returncode == status, (result.stdout, result.stderr)
    report = json.loads(result.stdout)
    assert report["greedy_reference"] and report["greedy_changes"] == report["logit_changes"] == 0
    return report


@torch.inference_mode()
def main():
    model = make_model()
    queries = 0
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe.json"
        for count, (prompts, plan) in enumerate(schedules(), 1):
            trace = observe(model, prompts, plan)
            queries += replay(path, trace)["queries"]
            if len(prompts) > 1 and all(prompt == prompts[0] for prompt in prompts):
                aliased = observe(model, prompts, plan, "alias")
                report = replay(path, aliased, 1)
                assert report["error"] == "gather_index"
                # Repair only the gather indices. Even padding, all cached
                # values, masks and positions matched the baseline already.
                patched = deepcopy(aliased)
                for old, new in zip(trace["frames"][1]["rows"], patched["frames"][1]["rows"], strict=True):
                    new["parent"] = old["parent"]
                assert patched == trace
    print(f"CPU Llama replayed {count} schedules with {queries} real queries. "
          "Gathering one row four times failed despite identical measured tensors.")


if __name__ == "__main__":
    main()
