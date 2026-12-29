#!/usr/bin/env python3
"""Run the TRL packer, SFT collator and a CPU Transformers causal LM offline."""

import argparse
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from datasets import Dataset
import numpy as np
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
from trl import pack_dataset
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/sft"
MASKS = ("completion_mask", "assistant_masks")
SEED = 3321


def pack(samples, max_length, modes=MASKS, allow_truncation=False):
    """Keep an audit column to read the real bin order back from Arrow."""
    if not 0 < max_length <= 512 or not samples:
        raise ValueError("CPU fixture needs nonempty samples and a bin budget in 1..512")
    rows = []
    for i, row in enumerate(samples):
        tokens = row["input_ids"]
        if not tokens or any(type(x) is not int or x < 0 or x >= 64 for x in tokens):
            raise ValueError("CPU fixture needs nonempty rows with IDs in [0,64)")
        for key in MASKS:
            if len(row[key]) != len(tokens) or any(type(x) is not int or x not in (0, 1) for x in row[key]):
                raise ValueError(f"invalid {key} at source row {i}")
            if key not in modes and not all(row[key]):
                raise ValueError(f"disabled {key} must be represented by all ones")
        if len(tokens) > max_length and not allow_truncation:
            raise ValueError("the whole-row profile rejects TRL's overlength truncation")
        rows.append({
            "input_ids": tokens,
            "source_row": [i] * len(tokens),
            **{key: row[key] for key in modes},
        })
    if sum(len(r["input_ids"]) for r in rows) > 512:
        raise ValueError("CPU fixture supports at most 512 tokens")
    packed = list(pack_dataset(Dataset.from_list(rows), seq_length=max_length, strategy="bfd"))
    bins = []
    for part in packed:
        owners = part.pop("source_row")
        indices = []
        offset = 0
        for size in part["seq_lengths"]:
            origin = owners[offset]
            if owners[offset:offset + size] != [origin] * size:
                raise ValueError("inconsistent row provenance")
            for name in ("input_ids", *modes):
                if part[name][offset:offset + size] != rows[origin][name][:max_length]:
                    raise ValueError(f"packing changed {name} of row {origin}")
            indices.append(origin)
            offset += size
        if offset != len(owners):
            raise ValueError("inconsistent seq_lengths")
        bins.append(indices)
    if sorted(i for b in bins for i in b) != list(range(len(samples))):
        raise ValueError("packer dropped or duplicated a row")
    return bins, packed


def first_keys(attentions):
    """Require the same contiguous support on every layer and every head."""
    if not attentions:
        raise ValueError("need actual eager attention probabilities")
    visible = attentions[0][0, 0] > 0
    first = visible.int().argmax(dim=-1)
    k = torch.arange(first.numel())
    expected = (k >= first[:, None]) & (k <= k[:, None])
    for p in attentions:
        if not torch.isfinite(p).all() or not torch.equal(p > 0, expected.expand_as(p)):
            raise ValueError("attention support is not a shared contiguous causal interval")
    return first.tolist()


def make_model():
    """Random weights only. Eager attention exposes the actual softmax support."""
    torch.manual_seed(SEED)
    config = LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        attn_implementation="eager", use_cache=False, attention_dropout=0.0,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(config)
    model.train()
    return model


def make_trainer(directory):
    args = TrainingArguments(
        output_dir=directory, use_cpu=True, disable_tqdm=True, report_to="none",
        remove_unused_columns=False, seed=SEED,
    )
    return Trainer(model=make_model(), args=args)


def collate(pieces, completion=True):
    return DataCollatorForLanguageModeling(
        pad_token_id=0, completion_only_loss=completion, padding_free=True,
    )(pieces)


def observed(trainer, samples, bins, max_length, batch, fault=None):
    """Intercept the real target and read the attention probabilities of the LM."""
    model = trainer.model
    inputs = {**batch, "output_attentions": True, "return_dict": True}
    if fault == "all-ones":
        # In the pinned model this suppresses packed position detection.
        inputs["attention_mask"] = torch.ones_like(batch["input_ids"])
    _, denom = trainer.get_batch_samples(iter([batch]), 1, torch.device("cpu"))
    if denom is None:
        raise ValueError("Trainer did not supply a token denominator")
    if fault == "dense-count":
        denom = batch["input_ids"].numel() - len(samples)
    n = int(denom)
    with patch.object(F, "cross_entropy", wraps=F.cross_entropy) as ce:
        if n:
            loss, out = trainer.compute_loss(model, inputs, return_outputs=True, num_items_in_batch=denom)
        else:
            # Diagnostic probe of the unguarded mean. The local policy skips backward.
            out = model(**inputs)
            loss = out.loss
            if not torch.isnan(loss):
                raise ValueError("expected NaN for the unguarded all-ignored mean")
    ce.assert_called_once()
    target = ce.call_args.args[1]
    if ce.call_args.kwargs["ignore_index"] != -100:
        raise ValueError("unexpected ignore index")
    if n and ce.call_args.kwargs["reduction"] != "sum":
        raise ValueError("expected token sum before the Trainer denominator")
    result = {
        "samples": samples, "bins": bins, "max_length": max_length,
        "batch": {k: v.tolist() for k, v in batch.items()},
        "trace": {
            "first_key": first_keys(out.attentions),
            "shifted_labels": target.tolist(), "num_items_in_batch": n,
            "skip_backward": n == 0,
        },
    }
    return result, out.logits, loss


def capture(samples: list[dict], max_length: int) -> dict:
    """Public integration entry point, with a single compact JSON-compatible result."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            trainer = make_trainer(directory)
            bins, pieces = pack(samples, max_length)
            return observed(trainer, samples, bins, max_length, collate(pieces))[0]
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def prepare_chat(directory, conversations, max_length):
    """Exercise SFTTrainer's own chat tokenization, masks, packing and collator."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast
    from trl import SFTConfig, SFTTrainer
    from trl.trainer import sft_trainer

    words = "pad unk eos user assistant red blue next choose small both".split()
    vocab = {word: i for i, word in enumerate(words)}
    raw = Tokenizer(WordLevel(vocab, unk_token="unk"))
    raw.pre_tokenizer = WhitespaceSplit()
    # Only assistant content is a generation span. Role markers, spaces,
    # the EOS sentinel and any previous assistant turns stay in context.
    template = (
        "{% for m in messages %}{{ m['role'] }} "
        "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}{% endgeneration %}"
        "{% else %}{{ m['content'] }}{% endif %} eos {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="pad", unk_token="unk", eos_token="eos",
        chat_template=template, model_max_length=512,
    )
    cfg = SFTConfig(
        output_dir=directory, max_length=max_length, assistant_only_loss=True,
        completion_only_loss=True, packing=True, packing_strategy="bfd",
        shuffle_dataset=False, use_cpu=True, bf16=False, fp16=False,
        disable_tqdm=True, report_to="none", seed=SEED,
    )
    # Observe the real pre-packing dataset without replacing the implementation.
    with patch.object(sft_trainer, "pack_dataset", wraps=pack_dataset) as spy:
        trainer = SFTTrainer(
            model=make_model(), args=cfg, train_dataset=Dataset.from_list(conversations),
            processing_class=tokenizer,
        )
    spy.assert_called_once()
    samples = list(spy.call_args.args[0])
    # Pack a second time with provenance tags and compare all original columns.
    bins, pieces = pack(samples, max_length)
    if pieces != list(trainer.train_dataset):
        raise ValueError("tagging changed the SFTTrainer packing result")
    return trainer, samples, bins, pieces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=EXAMPLES / "source.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    src = json.loads(args.source.read_text())
    # The upstream packer chooses the bins. A supplied witness is only a check.
    result = capture(src["samples"], src["max_length"])
    if "bins" in src and src["bins"] != result["bins"]:
        parser.error("supplied bins disagree with the TRL BFD execution order")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    else:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
