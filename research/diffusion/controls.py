"""Cross-model controls for H2b. See pilot.md for departures from upstream code."""
from __future__ import annotations

import math
import re
import time

import numpy as np
from scipy.special import log_softmax
import torch

from research.diffusion.align import WORD, dense_ids, markllm_unigram, source_lexicon, token_weights

METHODS = ("unigram", "dmark_bidir", "one_way", "h2")


class PackedPairs:
    """DMark's bidirectional shift, with portable packed iid Bernoulli(0.5) bits.

    The buffer uses big-endian bit order, as in numpy.packbits. Keeping the map
    packed even on GPU takes 302 MiB instead of 2.35 GiB for GPT-2. This
    implementation only reads entries for the base top-k candidates.
    """

    def __init__(self, vocab: int, seed: int, device: str = "cpu"):
        self.vocab = vocab
        rng = np.random.default_rng(seed)
        self.bits = rng.integers(0, 256, size=(vocab * vocab + 7) // 8, dtype=np.uint8)
        self.buf = torch.from_numpy(self.bits).to(device)
        self.delta = 1.0

    def _green(self, left, right):
        index = left * self.vocab + right
        return ((self.buf[index >> 3].long() >> (7 - (index & 7))) & 1).float()

    def __call__(self, completion, positions, candidates):
        last = completion.shape[1] - 1
        left = completion.gather(1, (positions - 1).clamp_min(0))
        right = completion.gather(1, (positions + 1).clamp_max(last))
        known_l = (positions > 0) & (left < self.vocab)
        known_r = (positions < last) & (right < self.vocab)
        left = torch.where(known_l, left, 0).unsqueeze(-1)
        right = torch.where(known_r, right, 0).unsqueeze(-1)
        return self.delta * (
            self._green(left, candidates) * known_l.unsqueeze(-1)
            + self._green(candidates, right) * known_r.unsqueeze(-1)
        )

    def scores(self, token_ids):
        """One score per string. No context from a prompt enters detection."""
        lengths = np.array([max(0, len(seq) - 1) for seq in token_ids])
        if not lengths.sum():
            return np.zeros(len(lengths))
        left = np.concatenate([np.asarray(seq[:-1], dtype=np.int64) for seq in token_ids])
        right = np.concatenate([np.asarray(seq[1:], dtype=np.int64) for seq in token_ids])
        index = left * self.vocab + right
        bits = (self.bits[index >> 3] >> (7 - (index & 7))) & 1
        hits = np.bincount(np.repeat(np.arange(len(lengths)), lengths), weights=bits, minlength=len(lengths))
        return (2.0 * hits - lengths) / np.sqrt(np.maximum(1, lengths))


class Mark:
    """Same fixed token table for AR or dLLM. Language is provided to score()."""

    def __init__(self, method, key, tables, tok, device="cpu"):
        self.method = method
        self.tok = tok
        self.key = key
        if method == "dmark_bidir":
            self.pairs = PackedPairs(tok.get_vocab_size(), key, device)
            return
        if method == "unigram":
            self.en = markllm_unigram(tok.get_vocab_size(), key)
            self.active = np.ones(len(self.en), dtype=bool)
        elif method in ("h2", "one_way"):
            iteration = int(method == "h2")
            self.en = token_weights(tables, tok, f"a{iteration}", key)
            self.de = dict(zip(tables["de"], tables[f"b{iteration}_{key}"], strict=True))
            self.active = np.array([v is not None for v in source_lexicon(tok)])
        else:
            raise ValueError(f"Unknown control {method}")
        self.table = torch.tensor(self.en, device=device, dtype=torch.float32)

    def bias(self, delta):
        if self.method == "dmark_bidir":
            self.pairs.delta = delta
            return self.pairs
        return self.table * delta

    def score(self, texts, language):
        """Return scores and counts of empty feature bags, always retokenizing."""
        if language not in {"en", "de"}:
            raise ValueError("Only en and de are supported")
        if self.method in {"one_way", "h2"} and language == "de":
            words = [WORD.findall(x.lower()) for x in texts]
            score = np.array([
                sum(self.de.get(w, 0.0) for w in doc) / math.sqrt(max(len(doc), 1))
                for doc in words
            ])
            return score, sum(not any(w in self.de for w in doc) for doc in words)
        ids = dense_ids(texts, self.tok)
        if self.method == "dmark_bidir":
            return self.pairs.scores(ids), sum(len(seq) < 2 for seq in ids)
        lengths = np.array([self.active[seq].sum() for seq in ids])
        score = np.array([self.en[seq].sum() for seq in ids]) / np.sqrt(np.maximum(1, lengths))
        return score, sum(not np.any(self.en[seq]) for seq in ids)


class Trace:
    """Small collection of top-k clean states, never used to detect text."""

    def __init__(self):
        self.steps = []

    def __call__(self, completion, positions, candidates, raw):
        self.steps.append(tuple(t.clone() for t in (completion, positions, candidates, raw)))

    def arrays(self, mark):
        shift = mark.bias(1.0)
        base, weights = [], []
        for x, positions, candidates, raw in self.steps:
            w = shift(x, positions, candidates) if callable(shift) else shift[candidates]
            weights.append(w.flatten(0, 1))
            base.append(raw.flatten(0, 1))
        return torch.cat(base).cpu().numpy(), torch.cat(weights).cpu().numpy()


def calibrate(trace, mark, target=0.12):
    """Fit one scalar on a frozen set of clean states, then leave it fixed."""
    t0 = time.perf_counter()
    logits, w = trace.arrays(mark)
    log_p = log_softmax(logits.astype(np.float64), axis=-1)

    def kl(delta):
        log_q = log_softmax(log_p + delta * w.astype(np.float64), axis=-1)
        return float(np.mean(np.sum(np.exp(log_q) * (log_q - log_p), axis=-1)))

    left, right = 0.0, 12.0
    maximum = kl(right)
    if maximum >= target:
        for _ in range(24):
            mid = (left + right) / 2.0
            if kl(mid) < target:
                left = mid
            else:
                right = mid
    return dict(
        delta=right, target=target, on_clean_states=kl(right), reached=maximum >= target,
        states=len(logits), no_choice_fraction=float(np.mean(np.ptp(w, axis=1) == 0)),
        seconds=time.perf_counter() - t0,
    )


def delete_words(text, source):
    """Remove floor(20%) whitespace groups. Preserve all remaining whitespace."""
    spans = list(re.finditer(r"\S+\s*", text))
    rng = np.random.default_rng(311_202 + int(source))
    dropped = set(rng.choice(len(spans), len(spans) // 5, replace=False))
    lead = text[:spans[0].start()] if spans else text
    return lead + "".join(m.group() for i, m in enumerate(spans) if i not in dropped)
