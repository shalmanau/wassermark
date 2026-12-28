"""S4b: translation transfer for frozen, single-item ranking rules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import kendalltau

from research.payload.live import inputs
from wassermark import wide_list as w
from .axis_fit import axis
from .pilot import HERE, render, targets, wide_group

SPEC = ((12, 8), (14, 16), (24, 8), (24, 16))


def ranker(model, direction):
    g = np.asarray(direction, dtype=np.float64)
    if g.shape != (384,) or not np.isfinite(g).all():
        raise ValueError("invalid ranking vector")
    return lambda x: float(np.dot(model.encode(x), g))


def test(items, score, *, begin=0, seed=2027, specs=SPEC):
    channel = w.WideList(seed, score)
    h = {}
    values = {lang: np.asarray([score(x) for x in arr[begin:]]) for lang, arr in items.items()}
    for lang in items:
        if lang == "en":
            continue
        x, y = values["en"], values[lang]
        h[lang] = dict(pearson=float(np.corrcoef(x, y)[0, 1]),
                       kendall_b=float(kendalltau(x, y).statistic))
    result = []
    for n, bits in specs:
        if begin % n:
            raise ValueError("incomplete block")
        count = len(items["en"]) // n
        numbers = targets(n, bits, count)
        counters = defaultdict(Counter)
        times = defaultdict(list)
        for j in range(begin // n, count):
            rows = {k: v[j*n:j*n+n] for k, v in items.items()}
            wide_group(channel, rows, numbers[j], bits, counters, times)
        result.append(dict(n=n, bits=bits, counts=render(counters)))
    return dict(correlation=h, scores=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "cache"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    items, model = inputs(args.corpus, args.cache)
    items = {lang: arr.ravel().tolist() for lang, arr in items.items()}
    axes = json.loads((HERE / "axes.json").read_text())
    source = np.stack([model.encode(x) for x in items["en"][:504]])
    target = np.stack([model.encode(x) for x in items["de"][:504]])
    indoor, _ = axis(source, target)
    rules = {
        "DE": ranker(model, axes["de"]["axis"]),
        "RU": ranker(model, axes["ru"]["axis"]),
        "PCA": ranker(model, axes["de"]["pca"]),
        "length": lambda x: sum(ch.isalpha() for ch in x),
        "random": w.semantic_ranker(model, 2027),
    }
    out = {}
    for method, score in rules.items():
        out[method] = test(items, score)
        print(method, [r["counts"]["de"]["correct_1"] for r in out[method]["scores"]], flush=True)
    for method, score in {**rules, "fit504": ranker(model, indoor)}.items():
        out[method + "_second"] = test(items, score, begin=504)
        print(method + "_second", [r["counts"]["de"]["correct_1"]
                                   for r in out[method + "_second"]["scores"]], flush=True)
    baseline = json.loads((HERE / "pilot.json").read_text())
    for item in out["random"]["scores"]:
        expected = next(r["counts"] for r in baseline["evaluation"]
                        if (r["n"], r["bits"], r["key"], r["method"]) ==
                        (item["n"], item["bits"], 2027, "semantic"))
        for cond, row in item["counts"].items():
            if row != expected[cond]:
                raise ArithmeticError("S4 pilot mismatch")
    (HERE / "axis_pilot.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
