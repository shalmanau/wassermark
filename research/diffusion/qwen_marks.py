"""Qwen3 H2 tables and equal-KL controls for EOS-terminated outputs.

Requires only the 151643 ordinary Qwen BPE types. Both AR and diffusion
tokenizers are truncated to this exact prefix before scoring or sampling.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
import time

import numpy as np
from scipy.special import log_softmax, logsumexp
from tokenizers import Tokenizer
import torch

from research.diffusion.align import OPUS_SHA256, digest, fit, train_dev
from research.diffusion.controls import Mark
from wassermark.diffusion import GPT2_REVISION
from wassermark.qwen3 import ORDINARY

DATA = {
    "opus100-de-en.parquet": (
        "https://huggingface.co/datasets/Helsinki-NLP/opus-100/resolve/"
        "805090dc28bf78897da9641cdf08b61287580df9/de-en/train-00000-of-00001.parquet", OPUS_SHA256),
    "validation.jsonl": (
        "https://raw.githubusercontent.com/THU-BPM/MarkLLM/55218a9f9783ad71b64d0c6a0006201b1fcf9d7d/"
        "dataset/wmt16_de_en/validation.jsonl", "82cfe63ba06113abb464c48f137a8a996bfbff01e16b220ca1f3f303217aecc2"),
    "gpt2-tokenizer.json": (
        f"https://huggingface.co/openai-community/gpt2/resolve/{GPT2_REVISION}/tokenizer.json",
        "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"),
}


def load_tables(args, fetch):
    t0 = time.perf_counter()
    if args.tables:
        path = args.tables
        stats = {"table_sha256": digest(path), "reused": True}
    else:
        raw = {name: fetch(args.cache / name, url, sig) for name, (url, sig) in DATA.items()}
        wmt = [json.loads(s) for s in raw["validation.jsonl"].read_text().splitlines()]
        train, _ = train_dev(raw["opus100-de-en.parquet"], wmt)
        if len(train) != 66_021:
            raise ValueError("OPUS-100 training sample changed")
        tok = Tokenizer.from_file(str(raw["gpt2-tokenizer.json"]))
        path = args.out / "tables.npz"
        stats = fit(train, tok, path)
    with np.load(path, allow_pickle=False) as data:
        tables = dict(data)
    if len(tables["en"]) != 13620 or len(tables["de"]) != 14346:
        raise ValueError("Expected frozen GPT-2 lexical feature sets")
    stats["seconds"] = time.perf_counter()-t0
    return tables, stats


class Ordinary:
    """Common tokenizer interface excluding extended, model-specific specials."""

    def __init__(self, tok):
        self.tok = tok

    def get_vocab_size(self):
        return ORDINARY

    def id_to_token(self, idx):
        return self.tok.id_to_token(idx)

    def encode_batch(self, texts, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError("This detector never inserts special tokens")
        batch = self.tok.encode_batch(texts, add_special_tokens=False)
        return [SimpleNamespace(ids=[i for i in row.ids if i < ORDINARY]) for row in batch]


def make_mark(method, key, tables, tokenizer, device="cpu"):
    mark = Mark("dmark_bidir" if method == "dmark_predict" else method,
                key, tables, Ordinary(tokenizer), device)
    if method == "dmark_predict":
        mark.pairs.predict_neighbors = True
    return mark


def fit_delta(values, weights, ordinary, target=0.08, cap=6.):
    """Fit on states up to and including the stop. Leave EOS mass unchanged.

    Given p(nonstop), KL(q||p) equals p(nonstop) times the conditional KL
    on ordinary tokens. No score shift applies to the two stop types.
    """
    t0 = time.perf_counter()
    if values.shape != weights.shape or values.shape != ordinary.shape or values.ndim != 2:
        raise ValueError("Incompatible trace arrays")
    if len(values) == 0 or not ordinary.any(axis=1).all():
        raise ValueError("Need at least one ordinary candidate at every recorded state")
    log_p = log_softmax(values.astype(np.float64), axis=-1)
    w = weights.astype(np.float64)
    conditional = np.where(ordinary, log_p, -np.inf)
    log_mass = logsumexp(conditional, axis=-1, keepdims=True)

    def kl(delta):
        shift = delta * w
        norm = logsumexp(conditional + shift, axis=-1, keepdims=True) - log_mass
        ratio = np.where(ordinary, shift - norm, 0.)
        return float(np.mean(np.sum(np.exp(log_p + ratio)*ratio, axis=-1)))

    left, right = 0., cap
    maximum = kl(right)
    if maximum >= target:
        for _ in range(24):
            mid = (left + right) / 2.
            if kl(mid) < target:
                left = mid
            else:
                right = mid
    return dict(delta=right, target=target, on_clean_states=kl(right), reached=maximum >= target,
                states=len(values), max_kl=maximum, cap=cap, seconds=time.perf_counter() - t0)


class Trace:
    def __init__(self):
        self.steps = []
        self.pending = []
        self.predict = None

    def preview(self, state):
        self.predict = state.clone()

    def __call__(self, state, positions, candidates, raw):
        if self.predict is None:
            raise RuntimeError("Missing predicted-neighbor context")
        self.pending.append((state.clone(), self.predict, positions.clone(), candidates.clone(), raw.clone()))
        self.predict = None

    def finish(self, lengths):
        for state, pred, pos, candidates, raw in self.pending:
            keep = pos <= lengths[:, None]
            self.steps.append((state, pred, pos, candidates, raw, keep))
        self.pending.clear()

    def save(self, path):
        if self.pending:
            raise ValueError("Cannot save an unfinished batch")
        arrays = {f"s{i}_{j}": t.cpu().numpy() for i, step in enumerate(self.steps) for j, t in enumerate(step)}
        np.savez_compressed(path, n_steps=len(self.steps), **arrays)

    @torch.inference_mode()
    def calibrate(self, mark):
        shift = mark.bias(1.0)
        values, weights, ordinary = [], [], []
        for state, pred, pos, choices, raw, keep in self.steps:
            safe = choices.clamp_max(ORDINARY - 1)
            if callable(shift):
                x = pred if getattr(shift, "predict_neighbors", False) else state
                w = shift(x.masked_fill(x >= ORDINARY, 151936), pos, safe)
            else:
                w = shift[safe]
            values.append(raw[keep])
            weights.append(w[keep])
            ordinary.append(choices[keep] < ORDINARY)
        return fit_delta(*(torch.cat(x).cpu().numpy() for x in (values, weights, ordinary)))
