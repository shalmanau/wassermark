"""One fixed lookup per shared ordinary Qwen BPE, blind whole-text detection.

The p-values below describe draws of an independent random key for a fixed
unaffected input. They are NOT calibrated across users of one fixed key.
Never choose a key after seeing a candidate answer.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom
from tokenizers import Tokenizer

VOCAB = 151643
KNOWN_TOKENIZERS = {
    "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",  # Qwen3 .6
    "6d55810de1daf81d1d1259355b4b85810385022ab745be68029295935a4eacf0",  # A2D
    "cb2105b66192c5a532e2a098dc899df86eca233b4faa48461211e4312c8b3568",  # Fast
    "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",  # Qwen2.5
}


def _unigram(seed, n=VOCAB):
    """MarkLLM's 50% permutation including odd-vocabulary handling."""
    raw = hashlib.sha256((seed % 2**64).to_bytes(8, "little")).digest()
    rng = np.random.default_rng(int.from_bytes(raw[:4], "little"))
    mask = np.arange(n) < n//2
    rng.shuffle(mask)
    return 2.*mask - 1.


def _tail(z):
    return .5 * math.erfc(z/math.sqrt(2))


def _fixed_types(tok, text):
    return {i for i in tok.encode(text, add_special_tokens=False).ids if i < VOCAB}


def _lexical_indicator(tok, mapping, text):
    """The first displayed word may have lost a leading space during streaming."""
    present = set()
    for current in (text, " "+text):
        present.update(int(mapping[i]) for i in _fixed_types(tok, current) if mapping[i] >= 0)
    return sorted(present)


def _hypergeom(types, hits, vocab=VOCAB):
    if not 0 < types < vocab or not 0 <= hits <= types:
        return 0., 1., 1.
    green = vocab//2
    prob = green/vocab
    variance = types*prob*(1-prob)*(vocab-types)/(vocab-1)
    z = (hits-types*prob)/math.sqrt(variance)
    p = float(hypergeom.sf(hits-1, vocab, green, types))
    best = float(hypergeom.sf(min(types, green)-1, vocab, green, types))
    return z, p, best


class ProseToken:
    def __init__(self, tokenizer_path, *, method, seed, table_path=None, words_only=False):
        path = Path(tokenizer_path)
        if path.is_dir():
            path = path/"tokenizer.json"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() not in KNOWN_TOKENIZERS:
                raise ValueError("Use a pinned Qwen tokenizer for detection")
        self.tok = Tokenizer.from_file(str(path))
        self.method = method
        self.words_only = bool(words_only)
        seed = int(seed)
        if method == "unigram":
            self._weights = _unigram(seed).astype(np.float32)
        elif method == "h2":
            if table_path is None:
                raise ValueError("H2 needs the EN/RU cross-fitted table")
            with np.load(table_path, allow_pickle=False) as table:
                if str(table["version"]) != "P2-1":
                    raise ValueError("Wrong prose table revision")
                self.mapping = np.asarray(table["mapping"], dtype=np.int32)
                self.basis = np.asarray(table["basis"], dtype=np.float64)
            if (self.mapping.shape != (VOCAB,) or self.basis.ndim != 2 or self.basis.shape[1] != 64
                    or self.mapping.min() < -1 or self.mapping.max() >= len(self.basis)
                    or not np.isfinite(self.basis).all()):
                raise ValueError("Invalid bilingual table")
            self._key = np.random.default_rng(seed).standard_normal(self.basis.shape[1])
            score = np.clip(self.basis@self._key, -2.5, 2.5)
            self._weights = np.zeros(VOCAB, dtype=np.float32)
            known = self.mapping >= 0
            self._weights[known] = score[self.mapping[known]]
        else:
            raise ValueError("method must be unigram or h2")

    def detect(self, text):
        """Whole input, never a scan over endpoints, fragments or keys."""
        if not isinstance(text, str):
            raise TypeError("Pass one text string")
        if self.words_only:
            from .wordcode import lexical_text
            text = lexical_text(text)
        else:
            text = text.strip()
        ids = [t for t in self.tok.encode(text, add_special_tokens=False).ids if t < VOCAB]
        unique = sorted(set(ids))
        report = dict(method=self.method, n_tokens=len(ids), n_unique=len(unique),
                      calibration="random_key", evidence=0, valid=False, score=0., pvalue=1.,
                      min_pvalue=1.)
        if not unique:
            return report
        if self.method == "unigram":
            hits = int(np.sum(self._weights[unique] > 0))
            z, p, bound = _hypergeom(len(unique), hits)
            report.update(n_green=hits, evidence=len(unique), valid=len(unique) < VOCAB,
                          score=z, pvalue=p, min_pvalue=bound)
        else:
            units = _lexical_indicator(self.tok, self.mapping, text)
            report["evidence"] = len(units)
            if units:
                v = self.basis[units].sum(axis=0)
                length = float(np.linalg.norm(v))
                if length > 0:
                    z = float(v@self._key)/length
                    report.update(valid=True, score=z, pvalue=_tail(z),
                                  min_pvalue=_tail(float(np.linalg.norm(self._key))))
        return report

    def shift_numpy(self, temperature=.46, strength=.85):
        """Logit shift *before* softmax temperature, for ordinary IDs only."""
        t, d = float(temperature), float(strength)
        if not math.isfinite(t) or t <= 0 or not math.isfinite(d) or d < 0:
            raise ValueError("Require positive temperature and nonnegative strength")
        return self._weights * np.float32(t*d)

    def llama_processor(self, temperature=.46, strength=.85):
        """Place first in llama-cpp-python's logits_processor list.

        Its callback precedes repetition penalties, candidate truncation and
        temperature. Later samplers can therefore change the effective tilt.
        """
        delta = self.shift_numpy(temperature, strength)
        def apply(input_ids, scores):
            if scores.ndim != 1 or len(scores) < VOCAB:
                raise ValueError("Unexpected Qwen logits")
            scores[:VOCAB] += delta
            return scores
        return apply
