"""H6a. Run on the 480 previously cached H4 development groups only."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from time import process_time_ns
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from scipy.special import ndtr

from batch_controls import CONTROLS, baseline_choices, baseline_pvalues, cross_check, verify
from wassermark.contrast import METHODS, expected_rows, fit, key_matrix
from wassermark.evaluation import paired_delta


KEYS = (2027, 2039, 2053)
N, DRAWS = 12, 512
ALPHAS = (0.01, 0.001)
SOURCE_SHA = "c1a7c5589867ccdb9a3b2af55c9a4c1d732f795a32496db3afc2a1f2eec0ab0b"


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def words(text):
    return re.findall(r"[^\W_]+", normalized(text), flags=re.UNICODE)


def lexical(a, b):
    x, y = Counter(words(a)), Counter(words(b))
    overlap = 2 * (x & y).total() / (x.total() + y.total())
    x, y = (Counter(re.findall(r"\d+", normalized(s))) for s in (a, b))
    return overlap, (x & y).total() / x.total() if x else np.nan


def load(asset, cache):
    if hashlib.sha256(asset.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("use the pinned ASSET validation file")
    first = next(pq.ParquetFile(asset).iter_batches(batch_size=480, use_threads=False)).to_pylist()
    texts = json.loads(cache.with_suffix(".json").read_text())
    assert texts["en"] == [s for row in first for s in row["simplifications"][:4]]
    x = np.load(cache.with_suffix(".npz"), allow_pickle=False)
    data = {}
    for lang in ("en", "de"):
        assert x[lang].shape == (40, 12, 4, 384)
        values = x[lang].astype(float).reshape(480, 4, -1)
        assert np.allclose(np.linalg.norm(values, axis=-1), 1.0, atol=1e-5)
        data[lang] = values
        data["len_" + lang] = np.array([len(words(t)) for t in texts[lang]]).reshape(480, 4)
    seen = []
    metrics = []
    for i, row in enumerate(first):
        en, de = [texts[lang][4*i:4*i+4] for lang in ("en", "de")]
        seen.append({normalized(t) for t in [row["original"], *en, *de] if t})
        metrics.append([lexical(row["original"], s) for s in en])
    data["f1"], data["numbers"] = np.moveaxis(np.asarray(metrics), -1, 0)
    return data, seen


def split(pool, fold):
    nominal = np.arange(160 * fold, 160 * (fold + 1))
    train = np.setdiff1d(np.arange(480), nominal)
    seen = set().union(*(pool[i] for i in train))
    actual = []
    for i in nominal:
        if seen.isdisjoint(pool[i]):
            actual.append(i)
            seen.update(pool[i])
    return train, np.array(actual)


def subset(data, ids, k):
    return {key: values[ids, :k] for key, values in data.items()}


def model_for(train, method):
    return fit(train["en"], train["de"], train["len_en"], train["len_de"], method)


def analysis(train, held, ids):
    values = {}
    features = {}
    reports = {}
    models = {}
    for method in METHODS:
        start = process_time_ns()
        model = model_for(train, method)
        elapsed = (process_time_ns() - start) / 1e6
        proposed = model.proposed(held["en"], held["len_en"])
        view = {"proposed": proposed}
        rows = {}
        for lang in ("en", "de"):
            vectors = model.observed(held[lang], held["len_" + lang])
            if not np.allclose(np.linalg.norm(vectors, axis=-1), 1, atol=1e-9, rtol=0):
                raise ValueError(f"{method} has a zero projected vector")
            view[lang] = vectors
            rows[lang] = expected_rows(proposed, vectors)
        values[method] = rows
        features[method] = view
        reports[method] = {
            "training_cpu_ms": elapsed, "key_dim": model.key_dim,
            "mu": {lang: float(row.mean()) for lang, row in rows.items()},
        }
        models[method] = model
    for name in METHODS:
        if name != "direct":
            reports[name]["delta_direct_minus_this_de"] = paired_delta(
                values["direct"]["de"], values[name]["de"], ids,
            )
    return reports, models, features, values


def quality(held, selections, lists):
    out = {}
    for name in ("len_en", "f1", "numbers"):
        original = held[name][:lists*N].reshape(lists, N, -1)
        valid = np.isfinite(original[:, :, 0])
        assert np.all(np.isfinite(original) == valid[:, :, None])
        selected = np.take_along_axis(original[:, None, :, :], selections[..., None], axis=-1)[..., 0]
        marked = selected.mean(axis=1)[valid]
        null = original.mean(axis=2)[valid]
        out[name] = {
            "usable": int(valid.sum()), "uniform": float(null.mean()),
            "chosen": float(marked.mean()), "delta": float((marked - null).mean()),
        }
    return out


def statistics(p0, p1):
    out = {}
    for alpha in ALPHAS:
        report = {}
        for j, seed in enumerate(KEYS):
            report[seed] = {
                "n": len(p0), "fp": int((p0[:, j] <= alpha).sum()),
                "tp": int((p1[:, j] <= alpha).sum()),
            }
        ci = p0[:, len(KEYS):] <= alpha
        hits = p1[:, len(KEYS):] <= alpha
        report["simulated"] = {
            "lists": len(p0), "keys_per_list": DRAWS, "n": int(hits.size),
            "fp": int(ci.sum()), "tp": int(hits.sum()),
            "fpr": float(ci.mean()), "tpr": float(hits.mean()),
        }
        out[alpha] = report
    return out


def positional_values(x, key, chosen):
    projected = np.einsum("nik,bnk->bni", x, key)
    selected = np.take_along_axis(projected, chosen[..., None], axis=2)[..., 0]
    return selected.sum(axis=1) / np.sqrt(N)


def time_inference(model, held, lists):
    key = key_matrix(2027, N, model.key_dim)
    encode, decode = [], []
    for _ in range(3):
        for i in range(lists):
            sl = slice(i*N, (i+1)*N)
            t0 = process_time_ns()
            selected = model.choose(held["en"][sl], held["len_en"][sl], key)
            t1 = process_time_ns()
            y = held["de"][sl][np.arange(N), selected]
            ly = held["len_de"][sl][np.arange(N), selected]
            t2 = process_time_ns()
            model.pvalue(y, ly, key)
            t3 = process_time_ns()
            encode.append((t1 - t0) / 1e6)
            decode.append((t3 - t2) / 1e6)
    return {
        "embedding_cpu_median_ms": float(np.median(encode)),
        "detection_cpu_median_ms": float(np.median(decode)),
    }


def simulate(held, ids, k, reports, models, features, values):
    lists = len(ids) // N
    dims = held["en"].shape[-1]
    fixed = np.stack([key_matrix(seed, N, dims) for seed in KEYS])
    controls = np.random.default_rng(28117).integers(k, size=480)[ids]
    out = {}
    worst = 0.0
    for method in (*METHODS, *CONTROLS):
        rng = np.random.default_rng(75411)
        results = {"en": [], "de": []}
        selections = []
        check = {"en": [], "de": []}
        for i in range(lists):
            sl = slice(i*N, (i+1)*N)
            reference = controls[sl][None, :]
            keys = np.concatenate([fixed, rng.standard_normal((DRAWS, N, dims))])
            if method in CONTROLS:
                x = held["en"][sl]
                choices = baseline_choices(x, keys, method)
                for lang in results:
                    y = held[lang][sl]
                    p0 = baseline_pvalues(y, keys, method, reference)
                    p1 = baseline_pvalues(y, keys, method, choices)
                    cross_check(x, y, keys[:3], method, choices[:3], p1[:3])
                    results[lang].append((p0, p1))
            else:
                model = models[method]
                keys = keys[:, :, :model.key_dim]
                x = features[method]["proposed"][sl]
                choices = np.einsum("nik,bnk->bni", x, keys).argmax(axis=2)
                for j in range(len(KEYS)):
                    chosen = model.choose(held["en"][sl], held["len_en"][sl], keys[j])
                    assert np.array_equal(choices[j], chosen)
                for lang in results:
                    y = features[method][lang][sl]
                    p0 = ndtr(-positional_values(y, keys, reference))
                    z1 = positional_values(y, keys, choices)
                    p1 = ndtr(-z1)
                    for j in range(len(KEYS)):
                        ind = np.arange(N), choices[j]
                        truth = model.pvalue(held[lang][sl][ind], held["len_" + lang][sl][ind], keys[j])
                        assert abs(float(p1[j]) - truth) < 1e-9
                    check[lang].append(z1[len(KEYS):])
                    results[lang].append((p0, p1))
            selections.append(choices[len(KEYS):])
        report = {"quality": quality(held, np.stack(selections), lists)}
        for lang, scores in results.items():
            p0, p1 = np.stack(scores).transpose(1, 0, 2)
            report[lang] = statistics(p0, p1)
        if method in METHODS:
            report.update(time_inference(models[method], held, lists))
            report["moment_check"] = {}
            for lang in results:
                draws = np.stack(check[lang])
                theory = np.sqrt(N) * values[method][lang][:N*lists].mean()
                stderr = np.sqrt(draws.var(axis=1, ddof=1).sum() / (DRAWS * lists**2))
                deviation = (draws.mean() - theory)/stderr
                worst = max(worst, float(abs(deviation)))
                report["moment_check"][lang] = {
                    "predicted": float(theory), "simulated": float(draws.mean()),
                    "se": float(stderr), "z": float(deviation),
                }
        out[method] = report
        print(k, method, reports.get(method, {}).get("mu", {}),
              report["de"][0.01]["simulated"]["tpr"], flush=True)
    if worst > 5:
        raise ArithmeticError(f"Monte Carlo signal mismatch: {worst:g} standard errors")
    return out, worst


def decision(fold):
    paired = fold["methods"]["residual"]["delta_direct_minus_this_de"]
    direct = fold["simulation"]["direct"]
    control = fold["simulation"]["semfield"]
    get_rate = lambda row: row["de"][0.01]["simulated"]["tpr"]
    quality = direct["quality"]
    tests = {
        "mean": fold["methods"]["direct"]["mu"]["de"] >= 0.24,
        "improvement": paired["delta"] >= 0.04 and paired["lo"] > 0,
        "detection": get_rate(direct) >= 0.10,
        "against_semfield": get_rate(direct) - get_rate(control) >= 0.02,
        "lexical": quality["f1"]["delta"] >= -0.02,
        "numbers": quality["numbers"]["delta"] >= -0.02,
        "length": abs(quality["len_en"]["delta"] / quality["len_en"]["uniform"]) <= 0.05,
    }
    return {"requirements": tests, "promote": all(tests.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify()
    data, groups = load(args.asset, args.cache)
    out = {"source_sha": SOURCE_SHA, "cache": {}, "folds": {}}
    for ext in (".json", ".npz"):
        out["cache"][ext] = hashlib.sha256(args.cache.with_suffix(ext).read_bytes()).hexdigest()
    for fold in (2, 0, 1):
        train_ids, held_ids = split(groups, fold)
        fold_report = {
            "heldout_nominal_start": 160*fold, "train_n": len(train_ids),
            "heldout_n": len(held_ids), "heldout_ids": held_ids.tolist(),
            "primary": fold == 2, "k": {},
        }
        for k in (4, 2):
            train = subset(data, train_ids, k)
            held = subset(data, held_ids, k)
            reports, models, features, values = analysis(train, held, held_ids)
            report = {"methods": reports}
            if fold == 2:
                report["simulation"], report["worst_z"] = simulate(
                    held, held_ids, k, reports, models, features, values
                )
                if k == 4:
                    out["decision"] = decision(report)
            fold_report["k"][k] = report
            print("fold", fold, k, "done", flush=True)
        out["folds"][fold] = fold_report
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(out["decision"])


if __name__ == "__main__":
    main()
