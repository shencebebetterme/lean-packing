"""Real CPU DDP windows, including local observations of every backward call."""

import argparse
from contextlib import nullcontext
import copy
from datetime import timedelta
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import distributed as dist
from torch import multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

WORLD, ACC, VOCAB = 2, 2, 8
SCALE = 10 ** 12
# Outer index is dataloader step, then rank, then packed sample, then token.
# Each pair contains token id and whether the token belongs to a completion.
DATA = [
    [[[[1, False], [2, False], [3, True], [4, True]], [[5, True], [6, True]]], []],
    [[[[1, False], [7, True]]], [[[3, True], [4, False], [5, True]]]],
    [[[[1, True]]], [[[2, False], [3, False]]]],
    [[], []],
    [[[[0, False], [1, True], [4, True]]], [[[7, False]]]],
]


def embedding():
    # A permutation of dyadic probabilities in each row. Loss in bits and
    # gradients of the natural-log loss have exact rational model values.
    row = torch.tensor([1, 2, 3, 4, 5, 6, 7, 7], dtype=torch.float64)
    weights = torch.stack([row.roll(-i) for i in range(VOCAB)]) * -math.log(2)
    return torch.nn.Embedding.from_pretrained(weights, freeze=False)


def packed(batch):
    ids, labels = [], []
    for row in batch:
        for pos, (token, keep) in enumerate(row):
            ids.append(token)
            labels.append(token if pos and keep else -100)
    ids = torch.tensor(ids, dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.long)
    return ids, labels, F.pad(labels, (0, 1), value=-100)[1:]


def reference(model, steps):
    # Independent active predecessor/target pairs, without flattened shifts.
    pairs = [(prev[0], token) for step in steps for batch in step for row in batch
             for prev, (token, keep) in zip(row, row[1:]) if keep]
    if not pairs:
        return 0, None, None
    ids, labels = torch.tensor(pairs).T
    loss = F.cross_entropy(model(ids), labels)
    return len(pairs), loss.detach(), torch.autograd.grad(loss, model.weight)[0]


def fixed(tensor):
    values = tensor.detach().flatten()
    assert torch.isfinite(values).all()
    return [round(x * SCALE) for x in values.tolist()]


def numbers(value, grad):
    if grad is None:
        assert value is None or value.item() == 0
        return []
    return fixed(value / math.log(2)) + fixed(grad)


def probe(ddp, rank, start, steps, mode):
    ref_count, ref_loss, ref_grad = reference(copy.deepcopy(ddp.module), steps)
    local = [packed(step[rank]) for step in steps]
    n = torch.tensor(sum((targets != -100).sum().item() for _, _, targets in local))
    dist.all_reduce(n)
    assert n.item() == ref_count
    ddp.zero_grad(set_to_none=True)
    value = torch.zeros((), dtype=torch.float64)
    records, readings = [], []
    for i, (ids, labels, targets) in enumerate(local):
        count = (targets != -100).sum().item()
        num, den = (WORLD, n.item()) if n.item() else (0, 1)
        if mode == "local-mean" and count:
            # Averaging microbatch means, assigning empty microbatches zero.
            den = WORLD * len(steps) * count
        sync, values, after = False, [], []
        if n.item():
            with ddp.no_sync() if i + 1 < len(steps) else nullcontext():
                sync = ddp.require_backward_grad_sync
                loss = F.cross_entropy(ddp(ids), targets, reduction="sum") / den * num
                value += loss.detach()
                if mode == "bad-backward":
                    # The recorded multiplier and loss remain correct. This
                    # real gradient-only fault must fail on the first hook.
                    loss.register_hook(lambda g: g / WORLD)
                local_grads = []
                with ddp.module.weight.register_hook(lambda g: local_grads.append(g.detach().clone())):
                    loss.backward()
                assert len(local_grads) == 1
                values = numbers(loss, local_grads[0])
                after = fixed(ddp.module.weight.grad)
        records.append(dict(step=start + i, rank=dist.get_rank(), targets=targets.tolist(),
                            count=count, numerator=num, denominator=den, sync=sync))
        readings.append(dict(input_ids=ids.tolist(), labels=labels.tolist(),
                             values=values, after_backward=after))
    dist.all_reduce(value)
    value /= WORLD
    grad = ddp.module.weight.grad
    if not ref_count:
        assert grad is None and value.item() == 0
    elif mode == "local-mean":
        assert abs(value.item() - ref_loss.item()) > 1e-3
        assert (grad - ref_grad).abs().max().item() > 1e-3
    elif mode == "bad-backward":
        torch.testing.assert_close(value, ref_loss, atol=1e-12, rtol=1e-12)
        assert (grad - ref_grad).abs().max().item() > 1e-3
    else:
        torch.testing.assert_close(value, ref_loss, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(grad, ref_grad, atol=1e-12, rtol=1e-12)
    measured = dict(rank=dist.get_rank(), values=numbers(value, grad))
    gathered = [None] * WORLD
    dist.all_gather_object(gathered, (records, readings, measured))
    observations, locals_by_rank, ranks = zip(*gathered, strict=True)
    bits = torch.round(ddp.module.weight.detach() / -math.log(2))
    assert torch.equal(bits * -math.log(2), ddp.module.weight.detach())
    window = dict(world=dist.get_world_size(), accumulation=ACC, start=start, total=len(DATA),
                  batches=[batch for step in steps for batch in step],
                  global_count=n.item(), update=grad is not None,
                  micros=[m for step in zip(*observations, strict=True) for m in step])
    evidence = dict(weight_bits=bits.long().flatten().tolist(),
                    locals=[l for step in zip(*locals_by_rank, strict=True) for l in step],
                    single=numbers(ref_loss, ref_grad), ranks=list(ranks))
    return window, evidence


def worker(rank, rendezvous, out):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=WORLD,
                            timeout=timedelta(seconds=120))
    try:
        ddp = DistributedDataParallel(embedding())
        for name, start in [("ddp", 0), ("empty", 2), ("tail", 4),
                            ("local-mean", 0), ("bad-backward", 0)]:
            window, probe_data = probe(ddp, rank, start, DATA[start:start + ACC], name)
            if rank == 0:
                if name != "bad-backward":
                    (out / f"{name}.json").write_text(json.dumps(window, indent=2) + "\n")
                record = {"window": window, "probe": probe_data}
                (out / "measured" / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("capture needs Python assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if torch.__version__.split("+")[0] != "2.8.0":
        parser.error("the reference capture uses torch 2.8.0")
    (args.out / "measured").mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as d:
        mp.spawn(worker, ((Path(d) / "store").as_uri(), args.out), nprocs=WORLD)
    print("DDP global token loss and gradients matched. Wrong scales and a backward hook diverged.")
