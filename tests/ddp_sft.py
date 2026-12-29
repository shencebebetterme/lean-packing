"""Observe one TRL-packed tiny Llama window using two CPU Gloo ranks."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from framework_sft import EXAMPLES, fixture, gradients, independent, max_delta, verify, versions
from capture_sft import collate, first_keys, make_model, make_trainer, pack
import torch
from torch import distributed as dist
from torch import multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

WORLD, STEPS = 2, 2


def pairs(row):
    return [[token, bool(c and a)] for token, c, a in zip(
        row["input_ids"], row["completion_mask"], row["assistant_masks"], strict=True,
    )]


def worker(rank, directory, src, pieces, full):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(directory / "store").as_uri(), rank=rank, world_size=WORLD,
        timeout=timedelta(seconds=120),
    )
    try:
        ddp = DistributedDataParallel(make_model())
        batches = [collate([pieces[step * WORLD + rank]]) for step in range(STEPS)]
        count = torch.tensor(sum(int(b["labels"].ne(-100).sum()) for b in batches))
        dist.all_reduce(count)
        assert count.item() == full["trace"]["num_items_in_batch"] > 0
        value, records, observed_logits = torch.zeros(()), [], []
        for step, batch in enumerate(batches):
            i = step * WORLD + rank
            with ddp.no_sync() if step + 1 < STEPS else nullcontext():
                sync = ddp.require_backward_grad_sync
                with patch.object(F, "cross_entropy", wraps=F.cross_entropy) as ce:
                    out = ddp(**batch, output_attentions=True, num_items_in_batch=count)
                ce.assert_called_once()
                targets = ce.call_args.args[1].tolist()
                start = sum(len(p["input_ids"]) for p in pieces[:i])
                stop = start + len(targets)
                for key in ("input_ids", "position_ids", "labels"):
                    assert batch[key][0].tolist() == full["batch"][key][0][start:stop]
                observed_logits.append((i, out.logits[0].detach()))
                assert full["trace"]["shifted_labels"][start:stop] == targets
                assert full["trace"]["first_key"][start:stop] == [
                    start + key for key in first_keys(out.attentions)
                ]
                # Trainer's summed loss has already been divided by the global
                # count. Compensate for DDP's averaging on the gradient path.
                loss = out.loss * WORLD
                value += loss.detach()
                loss.backward()
            records.append({
                "step": step, "rank": rank, "targets": targets,
                "count": sum(y != -100 for y in targets),
                "numerator": WORLD, "denominator": int(count), "sync": sync,
            })
        dist.all_reduce(value)
        value /= WORLD

        # A fresh deterministic model scores one source sample at a time.
        model = make_model()
        rows, terms = independent(model, src)
        for i, logits in observed_logits:
            max_delta(logits, torch.cat([rows[j] for j in full["bins"][i]]))
        expected = torch.stack(terms).mean()
        loss_delta = max_delta(value, expected)
        grad_delta = max(
            max_delta(parameter.grad, expected_grad)
            for parameter, expected_grad in zip(
                ddp.module.parameters(), gradients(model, expected), strict=True,
            )
        )
        gathered = [None] * WORLD
        dist.all_gather_object(gathered, records)
        if rank == 0:
            window = {
                "world": dist.get_world_size(), "accumulation": STEPS, "start": 0, "total": STEPS,
                "batches": [[pairs(src[i]) for i in b] for b in full["bins"]],
                "global_count": int(count), "update": True,
                "micros": [m for step in zip(*gathered, strict=True) for m in step],
            }
            (directory / "window.json").write_text(json.dumps(window))
            print(f"Two-rank Llama DDP vs independent rows, loss delta {loss_delta:.3g}, "
                  f"max gradient delta {grad_delta:.3g}")
    finally:
        dist.destroy_process_group()


def main(output):
    src = json.loads((EXAMPLES / "source.json").read_text())
    samples = src["samples"] + [{
        "input_ids": [3, 9, 8, 7, 6, 5, 4, 3],
        "completion_mask": [0, 0, 0, 0, 0, 0, 1, 1],
        "assistant_masks": [1] * 8,
    }]
    bins, pieces = pack(samples, src["max_length"])
    assert len(pieces) == WORLD * STEPS
    with TemporaryDirectory() as tmp:
        full, stats = verify(make_trainer(tmp), samples, bins, src["max_length"], pieces)
        assert stats["counts"] == [2, 4, 3, 0]
        directory = Path(tmp).resolve()
        mp.spawn(worker, args=(directory, samples, pieces, full), nprocs=WORLD, join=True)
        window = json.loads((directory / "window.json").read_text())
        fixture("llama-batch", full, output)
        fixture("llama-window", window, output)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("tests need Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="write records into a fresh directory")
    args = parser.parse_args()
    if args.write:
        args.write.mkdir()
    versions()
    torch.set_num_threads(1)
    main(args.write)
