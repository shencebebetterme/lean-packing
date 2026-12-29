"""Capture real CPU DDP windows and compare with independent single-process means."""

import argparse
from contextlib import nullcontext
import copy
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import distributed as dist
from torch import multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

WORLD, ACC, VOCAB = 2, 2, 8
# Outer index is dataloader step, then rank, then packed sample, then token.
# Each pair contains token id and whether the token belongs to a completion.
DATA = [
    [[[[1, False], [2, False], [3, True], [4, True]], [[5, True], [6, True]]], []],
    [[[[1, False], [7, True]]], [[[3, True], [4, False], [5, True]]]],
    [[[[1, True]]], [[[2, False], [3, False]]]],
    [[], []],
    [[[[0, False], [1, True], [4, True]]], [[[7, False]]]],
]


def packed(batch):
    ids, labels = [], []
    for row in batch:
        for pos, (token, keep) in enumerate(row):
            ids.append(token)
            labels.append(token if pos and keep else -100)
    ids = torch.tensor(ids, dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.long)
    return ids, F.pad(labels, (0, 1), value=-100)[1:]


def reference(model, steps):
    # Independent active predecessor/target pairs, without flattened shifts.
    pairs = [(prev[0], token) for step in steps for batch in step for row in batch
             for prev, (token, keep) in zip(row, row[1:]) if keep]
    if not pairs:
        return 0, None, None
    ids, labels = torch.tensor(pairs).T
    loss = F.cross_entropy(model(ids), labels)
    return len(pairs), loss.detach(), torch.autograd.grad(loss, model.weight)[0]


def probe(ddp, rank, start, steps, wrong):
    ref_count, ref_loss, ref_grad = reference(copy.deepcopy(ddp.module), steps)
    local = [packed(step[rank]) for step in steps]
    n = torch.tensor(sum((labels != -100).sum().item() for _, labels in local))
    dist.all_reduce(n)
    assert n.item() == ref_count
    ddp.zero_grad(set_to_none=True)
    value = torch.zeros((), dtype=torch.float64)
    records = []
    for i, (ids, labels) in enumerate(local):
        count = (labels != -100).sum().item()
        num, den = (WORLD, n.item()) if ref_count else (0, 1)
        if wrong and count:
            # Averaging microbatch means, assigning empty microbatches zero.
            den = WORLD * len(steps) * count
        sync = False
        if ref_count:
            with ddp.no_sync() if i + 1 < len(steps) else nullcontext():
                sync = ddp.require_backward_grad_sync
                loss = F.cross_entropy(ddp(ids), labels, reduction="sum") / den * num
                value += loss.detach()
                loss.backward()
        records.append(dict(step=start + i, rank=dist.get_rank(), targets=labels.tolist(),
                            count=count, numerator=num, denominator=den, sync=sync))
    dist.all_reduce(value)
    value /= WORLD
    grad = ddp.module.weight.grad
    if not ref_count:
        assert grad is None and value.item() == 0
    elif wrong:
        assert abs(value.item() - ref_loss.item()) > 1e-3
        assert (grad - ref_grad).abs().max().item() > 1e-3
    else:
        torch.testing.assert_close(value, ref_loss, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(grad, ref_grad, atol=1e-12, rtol=1e-12)
    gathered = [None] * WORLD
    dist.all_gather_object(gathered, records)
    return dict(world=dist.get_world_size(), accumulation=ACC, start=start, total=len(DATA),
                batches=[batch for step in steps for batch in step],
                global_count=n.item(), update=grad is not None,
                micros=[m for step in zip(*gathered) for m in step])


def worker(rank, rendezvous, out):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=WORLD,
                            timeout=timedelta(seconds=120))
    try:
        ddp = DistributedDataParallel(torch.nn.Embedding(VOCAB, VOCAB, dtype=torch.float64))
        for name, start in [("ddp", 0), ("empty", 2), ("tail", 4), ("local-mean", 0)]:
            record = probe(ddp, rank, start, DATA[start:start + ACC], name == "local-mean")
            if rank == 0:
                (out / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as d:
        mp.spawn(worker, ((Path(d) / "store").as_uri(), args.out), nprocs=WORLD)
    print("DDP global token loss and gradient matched, microbatch means diverged")
