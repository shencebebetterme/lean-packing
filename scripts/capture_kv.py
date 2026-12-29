#!/usr/bin/env python3
"""Measure CPU Llama's actual K/V tensors, attention support and logits.

Run offline. No downloaded weights, tokenizer, dataset or network service.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
import transformers
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM
from transformers.models.llama import modeling_llama

GRID = 10_000
LAYERS, HEAD_DIM, VOCAB = 2, 4, 8


@torch.inference_mode()
def make_model():
    if torch.__version__ != "2.8.0+cpu" or transformers.__version__ != "4.57.3":
        raise RuntimeError("requires torch 2.8.0+cpu and transformers 4.57.3")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    # One KV head, two query heads. Reproducible, small dyadic weights.
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=8, intermediate_size=12,
                      num_hidden_layers=LAYERS, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=HEAD_DIM, max_position_embeddings=64,
                      attention_dropout=0.0, attn_implementation="eager")
    model = LlamaForCausalLM(cfg).float().eval()
    generator = torch.Generator().manual_seed(453)
    for name, parameter in model.named_parameters():
        if name.endswith("norm.weight"):
            parameter.fill_(1)
        else:
            values = torch.randint(-8, 9, parameter.shape, generator=generator)
            parameter.copy_(values / (16 if "embed_tokens" in name else 64))
    return model


def grid(tensor):
    if not torch.isfinite(tensor).all():
        raise ValueError("nonfinite model output")
    return (tensor * GRID).round().long().tolist()


def forward(model, tokens, **kwargs):
    """Probe the values at eager attention, after RoPE and any cache update."""
    captured, positions, slots = [], [], []
    eager = modeling_llama.eager_attention_forward

    def attention(module, query, key, value, attention_mask, **options):
        if module.layer_idx != len(captured) or key.shape != value.shape or key.shape[1] != 1:
            raise ValueError("unexpected attention layout")
        output, weights = eager(module, query, key, value, attention_mask, **options)
        # A support list represents *all* heads. Check the observed nonzero
        # weights too, so a finite bias or an underflow cannot go unnoticed.
        if not ((attention_mask == 0) | (attention_mask == torch.finfo(query.dtype).min)).all():
            raise ValueError("expected an additive causal mask")
        mask = attention_mask.eq(0).expand_as(weights)
        live = mask.any(dim=-1)
        if not torch.equal(weights.gt(0)[live], mask[live]):
            raise ValueError("mask differs from attention weight support")
        if not torch.equal(mask, mask[:, :1].expand_as(mask)):
            raise ValueError("per-head masks differ")
        captured.append((key, value, mask[:, 0]))
        return output, weights

    def rotary(_module, args):
        positions.append(args[1])

    def attention_input(_module, _args, kw):
        slots.append(kw["cache_position"])

    def embeddings(_module, args):
        if not torch.equal(args[0], tokens):
            raise ValueError("model embedded different input IDs")

    handles = [model.model.rotary_emb.register_forward_pre_hook(rotary),
               model.model.embed_tokens.register_forward_pre_hook(embeddings)]
    handles += [layer.self_attn.register_forward_pre_hook(attention_input, with_kwargs=True)
                for layer in model.model.layers]
    try:
        with patch.object(modeling_llama, "eager_attention_forward", attention):
            result = model(input_ids=tokens, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != LAYERS or len(positions) != 1 or len(slots) != LAYERS:
        raise ValueError("incomplete Llama observation")
    if any(not torch.equal(x, slots[0]) for x in slots):
        raise ValueError("layer cache positions differ")
    if kwargs.get("use_cache"):
        for layer, (keys, values, _) in zip(result.past_key_values.layers, captured, strict=True):
            if not (torch.equal(layer.keys, keys) and torch.equal(layer.values, values)):
                raise ValueError("cache snapshot differs from attention inputs")
    scores = grid(result.logits)
    if not torch.equal(torch.tensor(scores).argmax(-1), result.logits.argmax(-1)):
        raise ValueError("grid changed greedy token")
    return captured, scores, positions[0].expand_as(tokens), slots[0]


def cell(layers, row, column):
    return [dict(key=grid(k[row, 0, column]), value=grid(v[row, 0, column])) for k, v, _ in layers]


def independent(model, prompt, continuation):
    """Generate the continuation one token at a time, without any cache."""
    ids = list(prompt)
    for _ in range(continuation):
        result = model(input_ids=torch.tensor([ids]), use_cache=False)
        ids.append(result.logits[0, -1].argmax().item())
    # Independently evaluate the full sequence in one no-cache pass.
    layers, scores, positions, slots = forward(model, torch.tensor([ids]), use_cache=False)
    expected = torch.arange(len(ids))
    if not torch.equal(positions[0], expected) or not torch.equal(slots, expected):
        raise ValueError("unexpected no-cache positions")
    for _, _, mask in layers:
        if not torch.equal(mask[0], torch.ones_like(mask[0]).tril()):
            raise ValueError("expected independent causal mask")
    steps = [dict(token=token, kv=cell(layers, 0, p), logits=scores[0][p])
             for p, token in enumerate(ids)]
    for p in range(len(prompt), len(ids)):
        logits = steps[p - 1]["logits"]
        if ids[p] != logits.index(max(logits)):
            raise ValueError("no-cache greedy continuation diverged")
    return dict(prompt=len(prompt), steps=steps)


class GatherProbe(TorchDispatchMode):
    """Follow each concrete K or V tensor through the reorder scope.

    Attribute an operation to its input object and require the resulting
    object to be installed on that same layer. Values can be identical
    across requests or even across all layers.
    """

    def __init__(self, cache):
        super().__init__()
        self.layers = tuple(cache.layers)
        self.current = [dict(key=layer.keys, value=layer.values) for layer in self.layers]
        self.calls = [dict(key=[], value=[]) for _ in self.layers]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.index_select.default:
            tensor, dim, indices = args
            owners = [(i, field) for i, pair in enumerate(self.current)
                      for field, src in pair.items() if src is tensor]
            if len(owners) != 1 or dim != 0 or indices.ndim != 1:
                raise ValueError("unsupported DynamicCache selection")
            layer, field = owners[0]
            self.calls[layer][field].append(indices.tolist())
            result = func(*args, **(kwargs or {}))
            self.current[layer][field] = result
            return result
        if func._schema.is_mutable:
            raise ValueError("in-place operations are unsupported during cache reorder")
        return func(*args, **(kwargs or {}))

    def finish(self, cache):
        for layer, original, pair in zip(cache.layers, self.layers, self.current, strict=True):
            if layer is not original or layer.keys is not pair["key"] or layer.values is not pair["value"]:
                raise ValueError("unexpected cache tensor after reorder")
        return self.calls


@torch.inference_mode()
def observe(model, prompts, plan, fault=None):
    first = plan[0][0]
    requests = [independent(model, prompt, sum(width for width, order in plan[1:] if i in order))
                for i, prompt in enumerate(prompts)]
    cache, frames, past, previous = DynamicCache(config=model.config), [], 0, []
    for turn, (width, order) in enumerate(plan):
        parents = [previous.index(i) for i in order] if turn else [None] * len(order)
        probe = GatherProbe(cache)
        if turn:
            index = torch.tensor(parents)
            if fault == "alias" and turn == 1:
                # Stress test with equal prompts. All histories then have the
                # same words, despite an incorrect many-to-one gather.
                index.zero_()
            parents = index.tolist()
            with probe:
                if fault in ("stale", "wrong") and turn == 1:
                    # The caller either omits the last layer or passes
                    # it an identity vector instead of the requested swap.
                    for layer in cache.layers[:-1]:
                        layer.reorder_cache(index)
                    if fault == "wrong":
                        cache.layers[-1].reorder_cache(torch.arange(len(parents)))
                else:
                    cache.reorder_cache(index)
        gathers = probe.finish(cache)
        pads = [first - len(prompts[i]) for i in order]
        masks = torch.arange(past + width)[None, :] >= torch.tensor(pads)[:, None]
        offsets = (masks.long().cumsum(-1) - 1).clamp_min(0)[:, -width:]
        ids = torch.tensor([[0 if j < pad else requests[i]["steps"][j - pad]["token"]
                             for j in range(past, past + width)] for i, pad in zip(order, pads, strict=True)])
        if fault == "hole" and turn == 1:
            masks[1, 1] = False
        if fault == "positions":
            offsets = None  # Default physical positions include the left padding.
        layers, logits, pos, slots = forward(model, ids, use_cache=True, past_key_values=cache,
                                             attention_mask=masks.long(), position_ids=offsets)
        rows = []
        for row, request in enumerate(order):
            queries = []
            for j in range(max(0, pads[row] - past), width):
                reads = [mask[row, j].nonzero().flatten().tolist() for _, _, mask in layers]
                queries.append(dict(token=ids[row, j].item(), position=pos[row, j].item(),
                                    slot=slots[j].item(), reads=reads, logits=logits[row][j]))
            rows.append(dict(request=request, parent=parents[row], queries=queries,
                             cache=[cell(layers, row, j) for j in range(past + width)]))
        frames.append(dict(width=width, rows=rows, gathers=gathers))
        past += width
        previous = order
    return dict(layers=LAYERS, headDim=HEAD_DIM, vocab=VOCAB, requests=requests, frames=frames)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = make_model()
    cases = ([[2, 5, 1], [6, 3]], [(3, [0, 1]), (2, [1, 0]), (1, [0])])
    other = ([[4], [2, 5, 1]], [(4, [1, 0]), (1, [0, 1]), (2, [1])])
    equal = ([[1], [1]], [(1, [0, 1]), (1, [1, 0])])
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("use an empty or absent output directory")
    for name, plan, fault in [("swap", cases, None), ("compact", other, None),
                              ("stale", cases, "stale"), ("hole", cases, "hole"),
                              ("positions", cases, "positions"), ("equal", equal, None),
                              ("skipped", equal, "stale"), ("wrong", equal, "wrong")]:
        result = observe(model, *plan, fault)
        with (args.out / f"{name}.json").open("x", encoding="utf-8") as f:
            print(json.dumps(result, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
