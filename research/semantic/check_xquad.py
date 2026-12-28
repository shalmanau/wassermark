"""Recompute the primary XQuAD pair using scalar public H8 functions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from research.assignment.design import attacks
from wassermark.assignment import slot_key
from wassermark.fractional import detect, mark

from .xquad import METHODS, VIEWS, SCENARIOS, FIXED, ALPHAS, RANDOM
from .xquad_data import LANGUAGES


def verify(root, output):
    report = json.loads((output / "xquad.json").read_text())
    rows = list(csv.DictReader((output / "xquad.csv").open()))
    masks = attacks("xqd", 12, 48)
    count = 0
    with np.load(root / "pvalues.npz", allow_pickle=False) as data:
        ids = data["ids"]
        assert ids.tolist() == report["eligible_articles"]
        matrix = data["delete__ru"]
        for i, article in enumerate(ids):
            x = np.load(root / "minilm-single-v1" / f"{article:02}.npy", allow_pickle=False)
            assert hashlib.sha256(x.astype("<f4").tobytes()).hexdigest() == report["embedding_sha256"][str(article)]
            x = x.astype(float)
            x /= np.linalg.norm(x, axis=2, keepdims=True)
            keep = masks["delete"].keep[article]
            seeds = np.random.default_rng([91081, int(article)]).integers(2**63 - 1, size=RANDOM)
            for k, seed in enumerate([*FIXED, *seeds]):
                key = slot_key(int(seed), 6, 384)
                for name, shape in (("U_linear6", "linear"), ("U_step6", "step")):
                    method = METHODS.index(name)
                    perm = mark(x[0], key, shape=shape)
                    for view, order in enumerate((perm, np.arange(12))):
                        expected = np.nan
                        if order is not None:
                            live = order[keep[order]]
                            assert len(live) == 9
                            result = detect(x[1, live], key, shape=shape)
                            if not result.abstained:
                                expected = result.pvalue
                        got = matrix[i, method, view, k]
                        if np.isnan(expected):
                            assert np.isnan(got)
                        else:
                            assert abs(expected - got) < 1e-8
                            assert all((got <= alpha) == (expected <= alpha) for alpha in ALPHAS)
                        count += 1
        tables = {name: data[name] for name in data.files if "__" in name}
        settings = set()
        for row in rows:
            key = tuple(row[name] for name in ("scenario", "lang", "method", "keys", "alpha"))
            assert key not in settings
            settings.add(key)
            values = tables[row["scenario"] + "__" + row["lang"]][:, METHODS.index(row["method"])]
            if row["keys"] == "random":
                values = values[..., len(FIXED):]
            else:
                j = FIXED.index(int(row["keys"]))
                values = values[..., j:j+1]
            for i, view in enumerate(VIEWS):
                obs = values[:, i]
                hits = obs <= float(row["alpha"])
                assert obs.size == int(row["n"])
                assert hits.sum() == int(row[view + "_k"])
                assert np.isnan(obs).sum() == int(row[view + "_skip"])
                assert abs(float(row[view + "_rate"]) - hits.mean()) < 1e-10
    assert len(settings) == len(SCENARIOS) * len(LANGUAGES) * len(METHODS) * (1+len(FIXED)) * len(ALPHAS)
    print(count, "primary p-values or abstentions and", len(rows), "summary rows matched.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    verify(**vars(p.parse_args()))
