"""A small bidirectional class language model for local editing costs."""

from __future__ import annotations

import gzip
import json
import re
from bisect import bisect_left
from functools import lru_cache
from math import log

TOKEN = re.compile(r"[^\W_]+|[.,?!:;«»…()—−–-]|\n+", re.UNICODE)
ROMAN = re.compile(r"[IVXLCDM]{2,}")
CATEGORIES = {"PREP", "CONJ", "PART", "ADVB", "NPRO", "PRED"}
NOMINAL = {"NOUN", "PRTF", "ADJF", "NPRO", "NUMR"}
BOUNDARY = "#."


def terms(text):
    return [m[0] for m in TOKEN.finditer(text)]


def normal(w):
    return w.lower().replace("ё", "е")


def preliminary(w):
    if not w.isalnum():
        return BOUNDARY if w[0] in ".?!…\n" else "#" + w
    if w.isdecimal():
        return "#year" if len(w) == 4 and "1000" <= w <= "2200" else "#digit"
    if ROMAN.fullmatch(w):
        return "#century"
    if w.isascii():
        return "#latin"
    if w.isupper() and len(w) > 1:
        return "#caps"
    return None


class Mapper:
    def __init__(self, frequent):
        from wassermark.meaning_syntax import _morphology

        self.morph = _morphology()
        self.frequent = set(frequent)
        self.convert = lru_cache(maxsize=400000)(self._classify)

    def _classify(self, w):
        tag = preliminary(w)
        if tag:
            return tag
        k = normal(w)
        if k in self.frequent:
            return k
        if w[0].isupper():
            return "#name"
        a = self.morph.parse(k)[0].tag
        if a.POS in NOMINAL:
            return "#" + str(a.POS) + str(a.case)
        if a.POS == "VERB":
            return "#" + str(a.POS) + str(a.tense)
        return "#" + str(a.POS)


def store(data, path):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    path.write_bytes(gzip.compress(raw.encode(), compresslevel=6, mtime=0))


class Model:
    def __init__(self, path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        self.index = {w: i for i, w in enumerate(data["names"])}
        self.vocab = len(self.index)
        self.uni = data["unigram"]
        self.bi = {int(k): v for k, v in data["bigram"].items()}
        self.tri = {int(k): v for k, v in data["trigram"].items()}
        self.freq = data["frequent"]
        self.total = sum(self.uni)
        self.bound = self.index[BOUNDARY]
        self.default = self.index["#None"]
        self.logprobs = lru_cache(maxsize=200000)(self._score)

    def _score(self, a, b, c):
        V = self.vocab
        ab = self.bi.get(a * V + b, 0)
        bc = self.bi.get(b * V + c, 0)
        abc = self.tri.get((a * V + b) * V + c, 0)
        ua, ub, uc = (max(self.uni[i], 1) for i in [a, b, c])
        ba = (ab + 25.0 * ua / self.total) / (ub + 25.0)
        fc = (bc + 25.0 * uc / self.total) / (ub + 25.0)
        f = (abc + 16.0 * fc) / (ab + 16.0)
        g = (abc + 16.0 * ba) / (bc + 16.0)
        h = -0.5 * (log(f) + log(g))
        return h, h + 0.5 * log((uc / self.total) * (ua / self.total))


class Document:
    def __init__(self, text, model):
        self.model = model
        mapper = Mapper(model.freq)
        self.label = lambda w: model.index.get(mapper.convert(w), model.default)
        matches = list(TOKEN.finditer(text))
        self.start = [m.start() for m in matches]
        self.seq = [model.bound] * 2 + [self.label(m[0]) for m in matches] + [model.bound] * 2

    def scores(self, e):
        cost = self.model.logprobs
        i, j = bisect_left(self.start, e.start), bisect_left(self.start, e.end)
        left, right = self.seq[i : i + 2], self.seq[j + 2 : j + 4]
        original = self.seq[i : j + 4]
        new = left + [self.label(w) for w in terms(e.text)] + right
        if new == original:
            return 0.0, 0.0

        def sums(vals):
            l, k = 0.0, 0.0
            for a, b, c in zip(vals, vals[1:], vals[2:]):
                x, y = cost(a, b, c)
                l += x
                k += y
            return l / (len(vals) - 2), k

        a, b = sums(original)
        x, y = sums(new)
        return x - a, y - b
