"""Additional CPU comparisons across 1–4 requests, including equal histories."""
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicLayer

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


def blind_faults(model, path):
    """Change actual operations without telling the scheduler or collector."""
    prompts, plan = [[1], [1]], [(1, [0, 1]), (1, [1, 0])]
    baseline = observe(model, prompts, plan)
    real = DynamicLayer.reorder_cache

    for mode, observed in [("missing", []), ("wrong", [[0, 1]]), ("twice", [[1, 0], [1, 0]])]:
        def change_values(layer, indices):
            layer.keys = layer.keys.index_select(0, indices)
            if mode == "wrong":
                layer.values = layer.values.index_select(0, indices.flip(0))
            if mode == "twice":
                layer.values = layer.values.index_select(0, indices).index_select(0, indices)

        with patch.object(DynamicLayer, "reorder_cache", change_values):
            trial = observe(model, prompts, plan)
        result = replay(path, trial, 1)
        assert result["error"] == "layer_gather"
        assert result["first"] == dict(frame=1, layer=0, field="value", actual=observed, expected=[[1, 0]])
        for pair in trial["frames"][1]["gathers"]:
            assert pair["key"] == [[1, 0]] and pair["value"] == observed
            pair["value"] = [[1, 0]]
        assert trial == baseline

    def discard_selected(layer, indices):
        old_keys = layer.keys
        real(layer, indices)
        layer.keys = old_keys  # Same values, different tensor object.

    with patch.object(DynamicLayer, "reorder_cache", discard_selected):
        try:
            observe(model, prompts, plan)
        except ValueError as error:
            assert "unexpected cache tensor" in str(error)
        else:
            raise AssertionError("discarded tensor passed the capture check")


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
                # Correcting only the caller's parent field still leaves
                # an independently observed many-to-one gather.
                patched = deepcopy(aliased)
                for old, new in zip(trace["frames"][1]["rows"], patched["frames"][1]["rows"], strict=True):
                    new["parent"] = old["parent"]
                assert replay(path, patched, 1)["error"] == "layer_gather"
                patched["frames"][1]["gathers"] = trace["frames"][1]["gathers"]
                assert patched == trace
        blind_faults(model, path)
    print(f"CPU Llama replayed {count} schedules with {queries} real queries. "
          "Aliasing, omitted, incorrect, repeated and discarded gathers were detected.")


if __name__ == "__main__":
    main()
