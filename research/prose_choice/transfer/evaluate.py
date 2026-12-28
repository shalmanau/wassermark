"""P3b. One persistent key or new random keys; no original text is used by these readers."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import ndtr

from research.prose_choice.choice import directions, quota_choice
from research.prose_choice.pilot import FIXED, load
from research.prose_choice.prepare import split
from research.prose_choice.transfer.data import LANGS, asset_data
from research.prose_choice.transfer.metric import fit, inner, moment_error, normalize


COMMON = 32
FRESH = 64
SERIES = (53351, 53357, 53359)
CUT = len(FIXED) * COMMON
B = 16


@dataclass
class Observation:
    lookup: dict
    ids: np.ndarray
    whole: np.ndarray
    matrix: np.ndarray
    texts: np.ndarray

    @classmethod
    def parse(cls, texts, whole, extra):
        lookup = {str(s): v for row, w in zip(texts, whole, strict=True)
                  for s, v in zip(row, w, strict=True)}
        lookup.update(extra)
        parts = [split(t) for t in texts.ravel()]
        if any(not p for p in parts):
            raise ValueError("unexpected empty observation")
        words = list(dict.fromkeys(t for p in parts for t in p))
        numbers = {s: i for i, s in enumerate(words)}
        values = np.stack([lookup[t] for t in words])
        ids = np.full((len(parts), max(map(len, parts))), -1, dtype=int)
        for i, p in enumerate(parts):
            ids[i, :len(p)] = [numbers[t] for t in p]
        return cls(lookup, ids.reshape(*texts.shape, -1), whole, values, texts)

    def decode(self, metric, seeds, choices, g):
        """Read only the actually observed segments; compare to the joined text interface."""
        features = metric(self.matrix)
        observed = self.ids[np.arange(len(self.ids)), choices].reshape(len(choices), -1)
        keep = observed >= 0
        count = keep.sum(axis=1)
        order = np.cumsum(keep, axis=1) - 1
        batch = np.broadcast_to(np.arange(len(g))[:, None], keep.shape)
        vals = (features[observed[keep]] * g[batch[keep], order[keep]]).sum(axis=-1)
        total = np.bincount(batch[keep], weights=vals, minlength=len(g)) / np.sqrt(count)
        for i in [0, COMMON, 2 * COMMON, CUT, -1]:
            text = " ".join(self.texts[np.arange(len(choices[i])), choices[i]])
            score = read_text(metric, text, seeds[i], self.lookup)
            if abs(total[i]-score) > 1e-8:
                raise ArithmeticError("text segmentation or key indexing disagreement")
        return total, count


def read_text(metric, text, seed, encoder):
    """Score only the paragraph and key, with the fixed learned metric and MiniLM."""
    parts = split(text)
    if not parts:
        return -np.inf
    if isinstance(encoder, dict):
        x = np.stack([encoder[p] for p in parts])
    else:
        x = encoder.encode(parts)
    v = metric(normalize(x))
    return float((directions(seed, *v.shape) * v).sum() / np.sqrt(len(v)))


def randomness(ix, m, d, length):
    seeds = [s for s in FIXED for _ in range(COMMON)]
    for s in SERIES:
        seeds.extend(np.random.default_rng([s, ix, 53501]).integers(1, 2**53, FRESH).tolist())
    if set(seeds[CUT:]) & set(FIXED) or len(set(seeds[CUT:])) != len(seeds) - CUT:
        raise ArithmeticError("overlapping key reuse and fresh-key conditions")
    rng = np.random.default_rng([ix, 53502])
    n = len(seeds)
    g = np.stack([directions(s, length, d) for s in seeds])
    group = rng.standard_normal((n, m, B, d))
    group[:, :, 0] = g[:, :m]
    shuffle = rng.random((n, m, B)).argsort(axis=-1)
    reference = rng.integers(4, size=(n, m))
    return seeds, g, group, shuffle, reference


def select(v, group, shuffle):
    n, m, b = group.shape[:3]
    scores = group @ v.transpose(0, 2, 1)
    labels = [quota_choice(z, order) for z, order in
              zip(scores.reshape(n*m, b, -1), shuffle.reshape(n*m, b), strict=True)]
    return np.asarray(labels).reshape(n, m)


def article(index, models, source, english, german, extra):
    x, xs = english
    y, ys = german
    m, _, d = x.shape
    obs = {"en": Observation.parse(xs, x, {}), "de": Observation.parse(ys, y, extra)}
    max_positions = max(int((o.ids >= 0).sum(axis=-1).max(axis=1).sum()) for o in obs.values())
    seeds, g, group, shuffle, ordinary = randomness(index, m, d, max_positions)
    pos = np.arange(m)
    quality = np.stack([
        np.array([[len(s.split()) for s in row] for row in xs]),
        np.einsum("mid,md->mi", x, source),
    ], axis=-1)
    results = {}
    for name, metric in models.items():
        t = process_time()
        weighted = metric(x)
        marked = select(weighted, group, shuffle)
        sender_cost = process_time() - t
        after = metric(y)
        raw_scores = {}
        for case, ids in (("positive", marked), ("control", ordinary)):
            raw_scores["known", case] = (after[pos, ids] * g[:, :m]).sum(axis=(1, 2)) / np.sqrt(m)
            for lang in LANGS:
                scores, sizes = obs[lang].decode(metric, seeds, ids, g)
                raw_scores[lang, case] = scores
                raw_scores["size_" + lang, case] = sizes
            if not np.all(raw_scores["size_en", case] == m):
                raise ArithmeticError("unexpected English boundary change")
        results[name] = {
            "scores": raw_scores,
            "quality": quality[pos, marked].mean(axis=1),
            "contrast": inner(weighted, after),
            "sender_cpu_s": sender_cost,
        }
    return results, quality.mean(axis=(0, 1)), seeds[CUT:]


def independent(root, models, count):
    with np.load(root / f"b_books_{count}.npz", allow_pickle=False) as data:
        stats = json.loads((root / f"b_books_{count}.json").read_text())
        result = {}
        for lang in LANGS:
            sizes = data[lang + "_lengths"]
            x = normalize(data[lang])
            segments = np.concatenate(([0], np.cumsum(sizes)))
            positions = np.arange(len(x)) - np.repeat(segments[:-1], sizes)
            if len(sizes) != count or len(x) != segments[-1]:
                raise ValueError("inconsistent held-out paragraph lengths")
            per_language = {}
            for name in ("raw", "transfer"):
                v = models[name](x)
                cells = {}
                for seed in FIXED:
                    z = directions(seed, sizes.max(), v.shape[-1])[positions]
                    scores = np.add.reduceat((v * z).sum(axis=1), segments[:-1]) / np.sqrt(sizes)
                    cells[str(seed)] = {
                        "mean": float(scores.mean()), "sd": float(scores.std()),
                        "fp": [int((ndtr(-scores) <= a).sum()) for a in (.01, .001)],
                    }
                per_language[name] = cells
            result[lang] = per_language
    return {"preprocessing": stats, "readings": result}


def run(root, asset, output, count):
    from research.prose_choice.transfer.summary import summarize

    pairs, audit, _ = asset_data(asset, root)
    start = process_time()
    models, diagnostics = fit(*pairs)
    diagnostics["fit_cpu_s"] = process_time() - start
    diagnostics["duplicates"] = audit
    de_texts, y, _ = load(root, "de")
    en_texts, english, _ = load(root, "en")
    x = english[:, :, 1:]
    diagnostics["out_of_domain"] = moment_error(
        models["transfer"], x.reshape(-1, 4, 384), y.reshape(-1, 4, 384),
    )
    with np.load(root / "b_parts.npz", allow_pickle=False) as parts:
        extra = dict(zip(parts["texts"], normalize(parts["vectors"]), strict=True))
    independent_results = independent(root, models, count)
    if independent_results["preprocessing"]["asset"] != audit:
        raise ArithmeticError("changing training split")
    raw, quality, seeds = [], [], []
    for i in range(len(x)):
        result, base, unique = article(
            i, models, english[i, :, 0], (x[i], en_texts[i, :, 1:]), (y[i], de_texts[i]), extra,
        )
        raw.append(result)
        quality.append(base)
        seeds.extend(unique)
        if i % 4 == 3:
            print("processed", i+1, "paragraphs", flush=True)
    if len(set(seeds)) != len(seeds):
        raise ValueError("unexpected overlap of fresh keys")
    report = summarize(raw, np.stack(quality), independent_results)
    report["training"] = diagnostics
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("gate", report["gate"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("asset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=256)
    args = p.parse_args()
    run(args.root, args.asset, args.output, args.count)

