"""Blind, variable-count P1 reading on a fixed-order paragraph. All encodings cached."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.special import ndtr, ndtri

from research.contrast.batch_controls import CONTROLS, baseline_choices, cross_check
from wassermark.minilm import MiniLM
from .core import choose, mean_score, means, optimal_mean, polar, read, split_text, unit
from .prepare import N, SELECTED, SYSTEMS, digest, write_json

SEEDS = (2027, 2039, 2053)
REPS = 128
MODES = ("two", "past", "diff", "raw")
METHODS = (*MODES, "read", "greedy", *CONTROLS)
CHANNELS = ("de", "en", "ref3", "ref12", "de_id", "en_id")
METRICS = ("words", "dice", "numbers", "adjacent_cos")
ALPHA = (0.01, 0.001)


class CachedEncoder:
    """MiniLM is only called on the visible sentence. No text goes into results."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.model = MiniLM(path)
        self.counter = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.counter.no_truncation()
        self.words = {}
        self.values = []
        self.long = set()
        self.time = 0.0

    def index(self, s):
        if s not in self.words:
            start = time.process_time()
            x = unit(self.model.encode(s).astype(float))
            self.time += time.process_time() - start
            if len(self.counter.encode(s).ids) > 128:
                self.long.add(s)
            self.words[s] = len(self.values)
            self.values.append(x)
        return self.words[s]

    def array(self, rows):
        return np.array([[self.values[self.index(s)] for s in row] for row in rows])


def count_features(a, x):
    features = []
    for row, ref in zip(a["en"], a["ref"], strict=True):
        target = Counter(re.findall(r"\w+", ref.casefold()))
        numbers = Counter(re.findall(r"\d+", ref))
        scores = []
        for s in row:
            words = Counter(re.findall(r"\w+", s.casefold()))
            nums = Counter(re.findall(r"\d+", s))
            dice = 2 * (words & target).total() / max(1, words.total() + target.total())
            recall = (nums & numbers).total() / numbers.total() if numbers else 1.0
            scores.append([words.total(), dice, recall])
        features.append(scores)
    adjacent = np.einsum("ikd,ijd->ikj", x[:-1], x[1:])
    return np.array(features), adjacent


def quality(features, idx):
    scores, adjacent = features
    if idx is None:
        local = scores.mean(axis=(0, 1))
        cos = adjacent.mean()
    else:
        local = scores[np.arange(len(scores)), idx].mean(axis=(0, 1))
        cos = adjacent[np.arange(len(adjacent)), idx[:, :-1], idx[:, 1:]].mean()
    return dict(zip(METRICS, map(float, [*local, cos]), strict=True))


def observations(a, d):
    changed = np.random.default_rng([91103, d]).choice(N, 3, replace=False)
    ref = [[s]*len(SYSTEMS) for s in a["ref"]]
    return dict(de=a["de"], en=a["en"],
                ref3=[ref[i] if i in changed else row for i, row in enumerate(a["en"])],
                ref12=ref, de_id=a["de"], en_id=a["en"]), sorted(changed.tolist())


def groups_by_count(rows, known, idx, encoder, splitter):
    groups = defaultdict(list)
    clean = 0
    for b, selected in enumerate(idx):
        units = tuple(row[j] for row, j in zip(rows, selected, strict=True))
        if known:
            visible = units
        else:
            visible = splitter(" ".join(units))
        clean += int(units == visible)
        if visible:
            groups[len(visible)].append((b, [encoder.index(t) for t in visible]))
    return groups, clean


def detector(y, key, name):
    """The visible tensor y is the only input apart from method and key."""
    if name in MODES or name in ("greedy", "read"):
        mode = {"read": "two", "greedy": "raw"}.get(name, name)
        u = read(y, mode)
        z = np.einsum("bid,bid->b", u, key) / np.sqrt(y.shape[1])
        return z, ndtr(-z)
    if name == "trait_pos":
        z = np.einsum("bid,bid->b", y, unit(key)) * np.sqrt(y.shape[-1] / y.shape[1])
    else:
        z = np.einsum("bd,bd->b", unit(y.sum(axis=1)), key[:, 0])
    return z, ndtr(-z) if name == "semfield" else 2 * ndtr(-np.abs(z))


class Reader:
    def __init__(self, a, d, encoder, g):
        self.encoder = encoder
        self.rules, self.changed = observations(a, d)
        self.key = g
        self.d = d
        self.split = lru_cache(maxsize=16384)(split_text)
        self.count = len(g)
        self.timing = Counter()

    def extend(self, length):
        if self.key.shape[1] >= length:
            return
        # Identical extras across methods and channels, generated slot-major.
        extra = np.concatenate([
            np.random.default_rng([91104, self.d, s]).normal(
                size=(length-N, REPS, self.key.shape[2])).transpose(1, 0, 2)
            for s in SEEDS], axis=0)
        self.key = np.concatenate((self.key[:, :N], extra), axis=1)

    def evaluate(self, name, channel, idx):
        enc = self.encoder
        start = time.process_time() - enc.time
        groups, clean = groups_by_count(self.rules[channel], channel.endswith("_id"),
                                        idx, enc, self.split)
        scores = np.zeros(self.count)
        p = np.ones(self.count)
        self.extend(max(groups, default=0))
        values = np.asarray(enc.values)
        for length, records in groups.items():
            b, locations = zip(*records, strict=True)
            indices = np.asarray(b)
            y = values[np.asarray(locations)]
            scores[indices], p[indices] = detector(y, self.key[indices, :length], name)
        self.timing[name] += time.process_time() - enc.time - start
        return dict(z=scores, p=p, clean=clean,
                    counts={m: len(entries) for m, entries in sorted(groups.items())})


def random_matrices(d, dim):
    def make(seed, fun):
        return np.concatenate([fun(np.random.default_rng([seed, d, s])) for s in SEEDS])
    g = make(91100, lambda r: r.normal(size=(REPS, N, dim)))
    h = make(91101, lambda r: r.normal(size=(REPS, N, len(SYSTEMS))))
    null = make(91102, lambda r: r.integers(len(SYSTEMS), size=(REPS, N)))
    return g, h, null


def compact(marked, null):
    row = {}
    for key, sample in (("t", marked), ("f", null)):
        row[key + "_count"] = sample["counts"]
        row[key + "_exact"] = sample["clean"]
        row[key + "_mean"] = float(sample["z"].mean())
        row[key + "_se"] = float(sample["z"].std(ddof=1) / np.sqrt(len(sample["z"])))
        for alpha in ALPHA:
            row[key + str(alpha)] = (sample["p"].reshape(len(SEEDS), REPS) <= alpha).sum(1).tolist()
    return row


def experiment(a, d, enc):
    x = enc.array(a["en"])
    de = enc.array(a["de"])
    g, h, null = random_matrices(d, x.shape[-1])
    reader = Reader(a, d, enc, g)
    features = count_features(a, x)
    measures = dict(uniform=quality(features, None), sampled=quality(features, null))
    for j, system in enumerate(SYSTEMS):
        measures[system] = quality(features, np.full((1, N), j))
    frames, choices, profiles = {}, {}, {}
    for name in METHODS:
        start = time.process_time()
        if name in MODES:
            frames[name] = polar(means(x, name))
            choices[name] = choose(frames[name], g, h)
        elif name == "read":
            choices[name] = choices["raw"]
        elif name == "greedy":
            choices[name] = np.einsum("ikd,bid->bik", x, g).argmax(axis=-1)
        else:
            choices[name] = baseline_choices(x, g, name)
        profiles[name] = dict(embed_cpu_ms=1000 * (time.process_time()-start) / len(g))
        measures[name] = quality(features, choices[name])
    data, neg_cache = {}, {}
    for name, idx in choices.items():
        by_channel = {}
        for channel in CHANNELS:
            marked = reader.evaluate(name, channel, idx)
            nk = ({"greedy": "raw", "read": "two"}.get(name, name), channel)
            if nk not in neg_cache:
                neg_cache[nk] = reader.evaluate(name, channel, null)
            negative = neg_cache[nk]
            record = compact(marked, negative)
            if channel == "ref12":
                assert np.array_equal(marked["p"], negative["p"])
            if name in CONTROLS and channel.endswith("_id"):
                y = x if channel == "en_id" else de
                cross_check(x, y, g[:4], name, idx[:4], marked["p"][:4])
            if name == "two":
                z = marked["z"].reshape(len(SEEDS), REPS)
                record["bit"] = (z > 0).sum(axis=1).tolist()
                record["bit_joint"] = (z > ndtri(0.995)).sum(axis=1).tolist()
            if channel.endswith("_id") and (name in MODES or name == "read"):
                frame = frames[name if name != "read" else "raw"]
                y = x if channel == "en_id" else de
                averages = means(y, name if name != "read" else "two")
                record["theory"] = mean_score(frame, averages)
                record["ideal"] = optimal_mean(averages)
            by_channel[channel] = record
        data[name] = by_channel
    for name, t in reader.timing.items():
        calls = 1 if name in ("read", "greedy") else 2
        profiles[name]["read_cpu_ms"] = 1000 * t / (len(g) * len(CHANNELS) * calls)
    reader.split.cache_clear()
    return dict(article=a["id"], replace=reader.changed, quality=measures,
                results=data, timing=profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.directory / "manifest.json").read_text())
    path = args.directory / "articles.json"
    if digest(path) != manifest["articles_sha256"]:
        raise ValueError("Prepared articles changed")
    articles = json.loads(path.read_text())
    if tuple((a["id"], a["start"]) for a in articles) != SELECTED:
        raise ValueError("Unexpected article windows")
    enc = CachedEncoder(args.model)
    start, wall = time.process_time(), time.perf_counter()
    results = []
    for d, a in enumerate(articles):
        results.append(experiment(a, d, enc))
        print("Completed", d+1, "of", len(articles), "articles.", len(enc.words),
              "unique inputs.", round(time.process_time()-start, 3), "CPU s.", flush=True)
    stats = dict(unique=len(enc.words), truncated=len(enc.long), cpu_s=enc.time)
    out = dict(manifest=manifest, seeds=SEEDS, reps=REPS, encoding=stats, articles=results,
               cpu_s=time.process_time()-start, wall_s=time.perf_counter()-wall)
    write_json(args.output, out)


if __name__ == "__main__":
    main()
