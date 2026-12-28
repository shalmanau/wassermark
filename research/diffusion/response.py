"""H2d: predict a local change in downstream scores from clean trajectories.

This script neither runs a generator nor opens any marked text. Compare the
frozen forecast to the final aggregate with response_compare.py separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from research.diffusion.align import SEEDS, digest
from research.diffusion.controls import Mark, METHODS, delete_words
from research.diffusion.response_translate import inputs, MT_SHA

VIEWS = ("en", "de", "cut")
BOOT = 3000
BOOT_SEED = 715


def path_scores(completion, steps, bias):
    """Actual centered path derivatives, raw additions and predictable variance."""
    n = len(completion)
    score, raw, variance = np.zeros((3, n), dtype=np.float64)
    for partial, positions, candidates, logits in steps:
        weights = (bias(partial, positions, candidates) if callable(bias) else bias[candidates])
        w = weights.cpu().numpy().astype(np.float64)
        p = softmax(logits.cpu().numpy().astype(np.float64), axis=-1)
        realized = completion.gather(1, positions)
        match = (candidates == realized.unsqueeze(-1)).cpu().numpy()
        if not (match.sum(-1) == 1).all():
            raise ValueError("A realized token was missing from, or repeated in, the observed candidates")
        actual = np.sum(w*match, axis=-1)
        conditional = np.sum(p*w, axis=-1)
        raw += actual.sum(axis=-1)
        score += (actual-conditional).sum(axis=-1)
        variance += np.sum(p*(w-conditional[..., None])**2, axis=(-1, -2))
    return score, raw, variance


def correlation(x, y):
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    xx = np.sum(x*x, axis=-1)
    yy = np.sum(y*y, axis=-1)
    denom = np.sqrt(xx*yy)
    return np.divide(np.sum(x*y, axis=-1), denom, out=np.full_like(denom, np.nan), where=denom > 0)


def forecast(x, y, indices):
    """Matrices have shape (method, key, source). Resample only the last axis."""
    point = correlation(x, y)
    if not np.all(np.isfinite(point)):
        return dict(defined=False, reason="constant score or detector")
    avg = point.mean(axis=1)
    boot = np.empty((len(indices), len(METHODS)))
    for i in range(0, len(indices), 100):
        batch = indices[i:i+100]
        corr = correlation(x[..., batch], y[..., batch])
        boot[i:i+len(batch)] = corr.mean(axis=1).T
    valid = np.isfinite(boot).all(axis=1)
    skipped = int((~valid).sum())
    if not valid.any():
        return dict(defined=False, reason="constant scores in every resample", skipped=skipped)
    boot = boot[valid]
    wins = boot == boot.max(axis=1, keepdims=True)
    rates = (wins/wins.sum(axis=1, keepdims=True)).mean(axis=0)
    by_method = {}
    for i, method in enumerate(METHODS):
        by_method[method] = dict(seed_r=point[i].tolist(), mean_r=float(avg[i]),
                                 ci95=np.quantile(boot[:, i], [.025, .975]).tolist(),
                                 fraction_first=float(rates[i]))
    order = [METHODS[k] for k in np.argsort(-avg, kind="stable")]
    unique = bool(np.sum(avg == avg.max()) == 1)
    gain = boot[:, -1] - np.max(boot[:, :-1], axis=1)
    return dict(defined=True, order=order, unique_winner=unique, skipped=skipped,
                intervals_usable=skipped <= .05*len(indices),
                stable=bool(unique and rates.max() >= .70 and rates[np.argmax(avg)] >= .70
                            and skipped <= .05*len(indices)),
                h2_minus_best_control=float(avg[-1] - avg[:-1].max()),
                ci95_h2_minus_best=np.quantile(gain, [.025, .975]).tolist(), methods=by_method)


@torch.inference_mode()
def run(args):
    frozen, path, tok, sources, texts = inputs(args.run, args.tokenizer, args.calibration)
    translation = json.loads(args.translations.read_text())
    rows, meta = translation["rows"], translation["meta"]
    if (meta["model_sha256"] != MT_SHA or meta["trace_sha256"] != frozen["trace_sha256"]
            or [x["source"] for x in rows] != sources or [x["en"] for x in rows] != texts):
        raise ValueError("Translations do not correspond to this clean trace")
    if digest(args.tables) != frozen["table_sha256"]:
        raise ValueError("Different token tables")
    with np.load(args.tables, allow_pickle=False) as f:
        tables = dict(f)
    with np.load(path, allow_pickle=False) as f:
        completion = torch.from_numpy(f["ids"])
        steps = [tuple(torch.from_numpy(f[f"t{j}_{k}"]) for k in range(4)) for j in range(int(f["steps"]))]
    if METHODS[-1] != "h2":
        raise RuntimeError("H2 must be last for control comparisons")
    all_scores = {key: np.empty((len(METHODS), len(SEEDS), len(rows)), dtype=np.float64)
                  for key in ("path", "raw", *VIEWS)}
    for r in rows:
        r["cut"] = delete_words(r["en"], r["source"])
    diagnostic = {}
    for i, method in enumerate(METHODS):
        for j, key in enumerate(SEEDS):
            mark = Mark(method, key, tables, tok)
            s, raw, info = path_scores(completion, steps, mark.bias(1.0))
            all_scores["path"][i, j] = s
            all_scores["raw"][i, j] = raw
            detail = dict(mean_s=float(s.mean()), var_s=float(s.var(ddof=1)),
                          information=float(info.mean()), zero_features={})
            for view in VIEWS:
                score, empty = mark.score([r[view] for r in rows], "de" if view == "de" else "en")
                all_scores[view][i, j] = score
                detail["zero_features"][view] = int(empty)
            diagnostic[f"{method}-{key}"] = detail
            del mark
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(rows), size=(BOOT, len(rows)))
    predictions = {view: forecast(all_scores["path"], all_scores[view], idx) for view in VIEWS}
    predictions["en_de"] = forecast(all_scores["en"], all_scores["de"], idx)
    predictions["raw_de"] = forecast(all_scores["raw"], all_scores["de"], idx)
    return dict(n_sources=len(rows), seed_keys=SEEDS, trace_sha256=frozen["trace_sha256"],
                table_sha256=frozen["table_sha256"], translation=meta,
                translations_sha256=digest(args.translations), boot=BOOT, bootstrap_seed=BOOT_SEED,
                diagnostics=diagnostic, predictions=predictions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path, help="Local clean replay manifest for an independent replication")
    for name in ("run", "tables", "tokenizer", "translations", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a separate output directory to preserve the frozen prediction")
    result = run(args)
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.out.write_text(payload+"\n")
    print("DE forecast", result["predictions"]["de"], flush=True)
