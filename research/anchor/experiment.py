"""H9a pilot. Anchored readout on the previously used 480 ASSET validation IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import process_time, process_time_ns

import numpy as np
from scipy.special import ndtr

from wassermark.anchor import (
    BINS, MODES, balanced_frame, choose, fit, geometry, moments, monotone_match,
)
from wassermark.evaluation import paired_delta
from seq_control import simulate as simulate_seqmark

# Reuse H6's split checks, seeds, quality measures, and exact scalar controls.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contrast"))
from pilot import load, split, subset, quality, statistics, DRAWS, KEYS, N
from batch_controls import baseline_choices, baseline_pvalues, cross_check

FIXED = len(KEYS)
LANGS = ("en", "de")
LOSSES = ("missing_reference", "missing_output")
ALIGNED = (*MODES, "anchor_mono", "greedy_anchor")


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def auxiliary(seed, k):
    return np.random.default_rng([68101, seed]).standard_normal((N, k))


def draws(g_rng, h_rng, k, d):
    g = np.concatenate([
        np.stack([np.random.default_rng(seed).standard_normal((N, d)) for seed in KEYS]),
        g_rng.standard_normal((DRAWS, N, d)),
    ])
    h = np.concatenate([
        np.stack([auxiliary(seed, k) for seed in KEYS]), h_rng.standard_normal((DRAWS, N, k)),
    ])
    return g, h


def gather(a, idx):
    return np.take_along_axis(a, idx[..., None], axis=-1)[..., 0]


def ratios(data, weights, idx, conditional=False):
    """For each selected candidate, normalized score or its conditional mean."""
    if conditional:
        # data is E[g | J=j] on the full pre-key pools.
        products = (data * weights).sum(axis=-1)[None]
    else:
        products = np.einsum("bnd,nkd->bnk", data, weights)
    numerator = gather(products, idx).sum(axis=1)
    variance = gather((weights * weights).sum(axis=-1)[None], idx).sum(axis=1)
    denominator = np.sqrt(variance)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12)


def direct_lost(model, source, versions, g, keep, mode):
    a = source[keep] if mode == "missing_reference" else source
    y = versions[keep] if mode == "missing_output" else versions
    return model.pvalue(a, y, g)


def lost(model, source, observations, g, keep, mode, oracle):
    """Match without access to the key or source IDs. Long side indexes g."""
    batch = np.arange(len(g))[:, None]
    short = np.broadcast_to(keep, (len(g), len(keep)))
    if mode == "missing_reference":
        cosines = np.einsum("rd,bnd->brn", source[keep], observations)
        mapped = short if oracle else monotone_match(cosines)
        anchor_ids, y_ids = short, mapped
    elif mode == "missing_output":
        cosines = observations[:, keep] @ source.T
        mapped = short if oracle else monotone_match(cosines)
        anchor_ids, y_ids = mapped, short
    else:
        raise ValueError(mode)
    dim = source.shape[-1]
    ref = source[anchor_ids].reshape(-1, dim)
    obs = observations[batch, y_ids].reshape(-1, dim)
    u = model.features(ref, obs).reshape(len(g), len(keep), dim)
    scale = np.linalg.norm(u, axis=(1, 2))
    numerator = (u * g[batch, mapped]).sum(axis=(1, 2))
    z = np.divide(numerator, scale, out=np.zeros_like(numerator), where=scale > 1e-12)
    return ndtr(-z), mapped == short


def score_loss(model, source, y, g, chosen, ref, index):
    subset_ids = np.sort(np.random.default_rng([68105, index]).permutation(N)[:9])
    metrics, all_hits = {}, {}
    for mode in LOSSES:
        hit = []
        for oracle in (False, True):
            ps = []
            for part in (ref, chosen):
                obs = y[np.arange(N), np.broadcast_to(part, (len(g), N))]
                p, exact = lost(model, source, obs, g, subset_ids, mode, oracle)
                ps.append(p)
                if not oracle:
                    hit.append(exact[FIXED:])
                    for j in range(FIXED):
                        actual = direct_lost(model, source, obs[j], g[j], subset_ids, mode)
                        if abs(p[j] - actual) > 1e-9:
                            raise ArithmeticError("alignment adapter mismatch")
            metrics[mode+("_oracle" if oracle else "")] = {"de": tuple(ps)}
        all_hits[mode] = np.stack(hit)
    return metrics, all_hits


def score_methods(models, features, x, y, source, ref, g, h, index):
    k = x.shape[1]
    b, aux = [np.stack(parts) for parts in zip(*(balanced_frame(r) for r in x), strict=True)]
    z = np.einsum("nkd,bnd->bnk", b, g) + np.einsum("nkj,bnj->bnk", aux, h)
    proposed = z.argmax(axis=-1)
    greedy = np.einsum("nkd,bnd->bnk", x, g).argmax(axis=-1)
    mu = k * moments(x)
    for j in range(FIXED):
        np.testing.assert_array_equal(proposed[j], choose(x, g[j], h[j]))
    selections, measurements, conditional = {}, {}, {}
    for name in ALIGNED:
        choice = greedy if name == "greedy_anchor" else proposed
        selections[name] = choice
        model, mode = models[name]
        report = {}
        for lang, observed in (("en", x), ("de", y)):
            u = features[name, lang][index*N:(index+1)*N]
            z0 = ratios(g, u, ref)
            z1 = ratios(g, u, choice)
            report[lang] = ndtr(-z0), ndtr(-z1)
            for j in range(FIXED):
                selected = observed[np.arange(N), choice[j]]
                direct = model.pvalue(source, selected, g[j], mode)
                if abs(report[lang][1][j] - direct) > 1e-9:
                    raise ArithmeticError("readout adapter mismatch")
            if name != "greedy_anchor":
                conditional[name, lang] = np.stack([
                    z1[FIXED:], ratios(mu, u, choice, conditional=True)[FIXED:],
                ])
        measurements[name] = report
    if k == 4:
        for name in ("semfield", "trait_pos"):
            centered = x - source[:, None]
            choice = baseline_choices(centered, g, name)
            method = "residual_" + name
            selections[method] = choice
            measurements[method] = {}
            for lang, observed in (("en", x), ("de", y)):
                shifted = observed - source[:, None]
                ps = tuple(baseline_pvalues(shifted, g, name, codes) for codes in (ref, choice))
                cross_check(centered, shifted, g[:FIXED], name, choice[:FIXED], ps[1][:FIXED])
                measurements[method][lang] = ps
    for name, (choice, report) in simulate_seqmark(source, x, y, ref, index, KEYS, DRAWS).items():
        selections[name] = choice
        measurements[name] = report
    aligned = {}
    if k == 4:
        extra, aligned = score_loss(models["anchor"][0], source, y, g, proposed, ref, index)
        measurements.update(extra)
    return measurements, selections, conditional, aligned


def prepare_models(train, held, reference_train, reference_test):
    start = process_time()
    main = fit(reference_train, train["en"], train["de"])
    cpu_ms = 1000 * (process_time() - start)
    mono = fit(reference_train, train["en"], train["en"])
    models = {name: (main, name) for name in MODES}
    models.update(anchor_mono=(mono, "anchor"), greedy_anchor=(main, "anchor"))
    table = {
        "train_cpu_ms": cpu_ms, "en_to_de": main.coefficients.tolist(),
        "only_en": mono.coefficients.tolist(), "train": {}, "held": {},
    }
    fields = {}
    for name, (model, mode) in models.items():
        for lang in LANGS:
            fields[name, lang] = model.features(reference_test, held[lang], mode)
        if name == "greedy_anchor":
            continue
        table["train"][name] = geometry(reference_train, train["en"], train["de"], model, mode)
        table["held"][name] = {
            lang: geometry(reference_test, held["en"], held[lang], model, mode) for lang in LANGS
        }
    return models, fields, table


def checks(records):
    a, expected = np.stack(records, axis=1)
    diff = a - expected
    se = float(np.sqrt(diff.var(axis=1, ddof=1).sum() / (DRAWS * len(diff)**2)))
    z = float(diff.mean()) / se if se > 0 else 0.
    if abs(z) > 5:
        raise ArithmeticError(f"joint transfer moments failed: {z:g} s.e.")
    return {
        "mean_per_sqrt_n": float(a.mean() / np.sqrt(N)),
        "mean_T": float(a.mean()), "conditional_mean_T": float(expected.mean()),
        "se_difference": se, "z_difference": z,
    }


def inference(main, source, x, y):
    g = np.random.default_rng(2027).standard_normal((N, x.shape[-1]))
    h = auxiliary(2027, x.shape[1])
    times = []
    for _ in range(3):
        for i in range(len(x) // N):
            sl = slice(i*N, (i+1)*N)
            t0 = process_time_ns()
            selected = choose(x[sl], g, h)
            t1 = process_time_ns()
            obs = y[sl][np.arange(N), selected]
            t2 = process_time_ns()
            main.pvalue(source[sl], obs, g)
            t3 = process_time_ns()
            times.append(((t1-t0)/1e6, (t3-t2)/1e6))
    a, b = np.median(times, axis=0)
    return {"mark_median_cpu_ms": float(a), "detect_median_cpu_ms": float(b)}


def run_k(data, reference, train_ids, held_ids, k, prior):
    train, held = subset(data, train_ids, k), subset(data, held_ids, k)
    train_r, test_r = reference[train_ids], reference[held_ids]
    models, features, info = prepare_models(train, held, train_r, test_r)
    lists = len(held_ids) // N
    control = np.random.default_rng(28117).integers(k, size=480)[held_ids]
    g_rng, h_rng = np.random.default_rng(75411), np.random.default_rng(68101)
    out = {"fit": info, "lists": lists, "per_list": DRAWS, "methods": {}}
    measurements, choices, expected, matching = {}, {}, {}, {}
    for i in range(lists):
        region = slice(i*N, (i+1)*N)
        xx, yy = [held[lang][region] for lang in LANGS]
        g, h = draws(g_rng, h_rng, k, xx.shape[2])
        measured, picked, moments_by_case, alignment = score_methods(
            models, features, xx, yy, test_r[region], control[region][None], g, h, i,
        )
        for name, langs in measured.items():
            for lang, pair in langs.items():
                measurements.setdefault((name, lang), []).append(pair)
        for name, selections in picked.items():
            choices.setdefault(name, []).append(selections[FIXED:])
        for label, vals in moments_by_case.items():
            expected.setdefault(label, []).append(vals)
        for label, vals in alignment.items():
            matching.setdefault(label, []).append(vals)
        print(k, "lists", i+1, flush=True)
    by_list = {}
    for (name, lang), rows in measurements.items():
        p0, p1 = np.stack(rows).transpose(1, 0, 2)
        assert np.isfinite(p0).all() and np.isfinite(p1).all()
        entry = out["methods"].setdefault(name, {})
        entry[lang] = statistics(p0, p1)
        if lang == "de":
            by_list[name] = (p1[:, FIXED:] <= .01).mean(axis=1)
            entry["tpr_by_list"] = by_list[name].tolist()
        if (name, lang) in expected:
            entry.setdefault("moments", {})[lang] = checks(expected[name, lang])
    for name, groups in choices.items():
        selected = np.stack(groups)
        entry = out["methods"][name]
        entry["quality"] = quality(held, selected, lists)
        entry["index_frequencies"] = (np.bincount(selected.ravel(), minlength=k)/selected.size).tolist()
    out["alignment"] = {}
    for name, groups in matching.items():
        out["alignment"][name] = {}
        for side, matches in zip(("null", "marked"), np.stack(groups, axis=1), strict=True):
            out["alignment"][name][side] = {
                "correct_pairs": int(matches.sum()), "all_pairs": int(matches.size),
                "correct_lists": int(matches.all(axis=-1).sum()), "all_lists": lists*DRAWS,
            }
    out["pairing"] = {
        name: paired_delta(by_list["anchor"], values, range(lists), seed=68104)
        for name, values in by_list.items() if name != "anchor"
    }
    out["H6a_controls"] = {
        name: prior["folds"]["2"]["k"][str(k)]["simulation"][name]["de"]
        for name in ("length", "raw", "cca_mono", "semfield", "field_joint", "trait_pos")
    }
    out["inference"] = inference(models["anchor"][0], test_r, held["en"], held["de"])
    print(k, "rates", {name: float(par.mean()) for name, par in by_list.items()}, flush=True)
    return out


def decision(test):
    def tpr(name):
        return test["methods"][name]["de"][.01]["simulated"]["tpr"]

    main = test["methods"]["anchor"]
    measured = main["de"][.01]["simulated"]
    q = main["quality"]
    primary = {
        "tpr": measured["tpr"] >= .15,
        "fpr": measured["fpr"] <= .02,
        "no_full_reference": tpr("missing_reference") >= .10,
        "lexical": abs(q["f1"]["delta"]) <= .02,
        "numbers": abs(q["numbers"]["delta"]) <= .02,
        "length": abs(q["len_en"]["delta"]/q["len_en"]["uniform"]) <= .05,
    }
    for control in ("raw", "seq_source"):
        difference = test["pairing"][control]
        primary[control] = difference["delta"] >= .05 and difference["lo"] > 0.
    simple = max(tpr(s) for s in ("subtract", "subtract_unit", "tangent"))
    additional = {
        "beyond_simple": measured["tpr"] - simple >= .02,
        "beyond_radial": measured["tpr"] > tpr("radial"),
    }
    return {"primary": primary, "additional": additional, "pilot": all(primary.values()),
            "continue_fitted_version": all(primary.values()) and all(additional.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=Path(__file__).parent.parent / "contrast" / "pilot.json",
                        help="matched H6a report from the same translation and embedding cache")
    args = parser.parse_args()
    prior = json.loads(args.prior.read_text())
    for ext, digest in prior["cache"].items():
        assert hashlib.sha256(args.cache.with_suffix(ext).read_bytes()).hexdigest() == digest
    data, groups = load(args.asset, args.cache)
    for lang in LANGS:
        data[lang] = unit(data[lang])
    recorded = json.loads(args.reference.with_suffix(".json").read_text())
    reference = np.load(args.reference.with_suffix(".npy"), allow_pickle=False)
    assert reference.shape == (480, 384)
    assert hashlib.sha256(reference.astype("<f4").tobytes()).hexdigest() == recorded["embedding_sha256"]
    assert recorded["source_sha"] == prior["source_sha"]
    train_ids, held_ids = split(groups, 2)
    assert list(held_ids) == prior["folds"]["2"]["heldout_ids"]
    out = {"reference": recorded, "cache": prior["cache"], "cosine_cuts": BINS, "k": {}}
    for k in (4, 2):
        start = process_time()
        out["k"][k] = run_k(data, unit(reference.astype(float)), train_ids, held_ids, k, prior)
        out["k"][k]["analysis_cpu_s"] = process_time() - start
    out["decision"] = decision(out["k"][4])
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(out["decision"], flush=True)


if __name__ == "__main__":
    main()
