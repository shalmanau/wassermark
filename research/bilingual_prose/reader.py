"""Model-free test reader for bilingual S20 controls, for public research seeds.

The normal-coordinate generator is a reproducibility device. The mathematical
null distribution in THEORY.md assumes ideal independent normal coordinates.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
from math import sqrt
from pathlib import Path
import re
import unicodedata

import numpy as np
from scipy.special import ndtr, ndtri

DIGESTS = {
    "ru-en": "844e8080c1f6a3858de25ecbd08f691198413d6a1e5e1e16e260bfe3b3fa7665",
    "en-ru": "4a1f0ace57a266e2b51530d40cb01da528069a0dd55c9cdc3beaeb2f4a28748e",
}
TOKEN = re.compile(r"[a-z]+|[а-я]+")
END = re.compile(r"[.!?…]+")
Vector = dict[str, float]


def normalize(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower().replace("ё", "е")


def split(text: str) -> list[str]:
    return [s.strip() for s in END.split(normalize(text)) if TOKEN.search(s)]


def dictionary_rows(path: Path, direction: str):
    data = (path/(direction+".txt")).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[direction]:
        raise ValueError(f"{direction} dictionary differs from registered MUSE")
    for line in data.decode().splitlines():
        terms = normalize(line).split()
        if len(terms) != 2:
            continue
        a, b = terms if direction == "ru-en" else terms[::-1]
        if re.fullmatch(r"[а-я]+", a) and re.fullmatch("[a-z]+", b):
            yield a, b


def coordinates(j: int, token: str, seeds: list[int]) -> np.ndarray:
    prefix = f"S20/{j}/{token}/".encode()
    # Open midpoint grid keeps inverse CDF finite at both endpoints.
    raw = np.fromiter((int.from_bytes(
        hashlib.blake2b(prefix + str(k).encode(), digest_size=8).digest(), "big"
    ) >> 12 for k in seeds), dtype=np.float64, count=len(seeds))
    return ndtri((raw + .5) / (1 << 52))


class Reader:
    def __init__(self, path: Path | None, mode="soft"):
        if mode not in ("soft", "word", "hard"):
            raise ValueError(mode)
        self.mode = mode
        self.mapping: dict[str, tuple[str,...]] = {}
        self.morph = None
        self.lemmas: dict[str, str] = {}
        if mode == "word":
            return
        if path is None:
            raise ValueError("Need a MUSE dictionary directory")
        import pymorphy3

        self.morph = pymorphy3.MorphAnalyzer()
        if mode == "soft":
            cross = defaultdict(set)
            for x, y in dictionary_rows(path, "ru-en"):
                cross[x].add(y)
            self.mapping = {x:tuple(sorted(ys)) for x,ys in cross.items()}
            return
        parent = {}

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for direction in DIGESTS:
            for a, b in dictionary_rows(path, direction):
                parent.setdefault(a, a)
                parent.setdefault(b, b)
                x, y = sorted([root(a),root(b)])
                parent[y] = x
        self.mapping = {x:(root(x),) for x in parent}

    def pivots(self, word: str) -> tuple[str,...]:
        if word in self.mapping:
            return self.mapping[word]
        if self.morph is None or not re.fullmatch("[а-я]+", word):
            return (word,)
        if word not in self.lemmas:
            self.lemmas[word] = normalize(self.morph.parse(word)[0].normal_form)
        return self.mapping.get(self.lemmas[word], (word,))

    def vector(self, sentence: str) -> Vector:
        terms = defaultdict(float)
        for word in sorted(set(TOKEN.findall(normalize(sentence)))):
            vals = self.pivots(word)
            weight = 1 / sqrt(len(vals))
            for val in vals:
                terms[val] += weight
        norm = sqrt(sum(v*v for v in terms.values()))
        return {word:v/norm for word,v in terms.items()} if norm else {}

    def score(self, text: str, seed: int) -> float:
        sentences = split(text)
        if not sentences:
            return -float("inf")
        total = 0.
        for j, phrase in enumerate(sentences):
            for token, value in self.vector(phrase).items():
                total += value * coordinates(j, token, [seed])[0]
        return float(total/sqrt(len(sentences)))

    def pvalue(self, text: str, seed: int) -> float:
        return float(ndtr(-self.score(text, seed)))
