"""H2e. Local power at zero bias, averaged over a random Gaussian or sphere key.

Consumes only the clean H2d tuning trace, never a marked or held-out output.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import owens_t, softmax
from scipy.stats import chi2, norm

from research.diffusion.align import SEEDS, digest
from research.diffusion.controls import Mark, delete_words
from research.diffusion.response_translate import inputs

METHODS = ("unigram", "one_way", "h2")
VIEWS = ("en", "de", "cut")
LEVELS = (.01, .001)
BOOT, BOOT_SEED = 3000, 715


def directions(w):
    sizes = np.linalg.norm(w, axis=-1, keepdims=True)
    return np.divide(w, sizes, out=np.zeros_like(w, dtype=float), where=sizes > 0)


def path_features(ids, steps, table):
    """Conditional vector scores and the sum of conditional covariance matrices."""
    n, rank = len(ids), table.shape[1]
    score = np.zeros((n, rank))
    covariance = np.zeros((n, rank, rank))
    covered = []
    for pos, cand, logits in steps:
        p = softmax(logits.astype(float), axis=-1)
        match = cand == np.take_along_axis(ids, pos, axis=1)[..., None]
        if not (match.sum(-1) == 1).all():
            raise ValueError("Invalid candidate set")
        u = table[cand].astype(float)/math.sqrt(rank)
        centered = u - np.sum(p[..., None]*u, axis=2, keepdims=True)
        score += (match[..., None]*centered).sum((1, 2))
        covariance += np.einsum("bth,bthr,bthq->brq", p, centered, centered)
        covered.append(pos)
    if not (np.sort(np.hstack(covered)) == np.arange(ids.shape[1])).all():
        raise ValueError("Missing or repeated commit position")
    return score, covariance


def geometry(v, alpha):
    """Exact random-key variation of the rejection fraction on these fixed rows."""
    n = len(v)
    u = v[np.any(v != 0, axis=-1)]
    z = norm.isf(alpha)
    gram = np.clip(u@u.T, -1., 1.)
    # Owen's T identity for two equal thresholds. Limit is zero at corr=-1.
    ratio = np.divide(1-gram, 1+gram, out=np.full_like(gram, np.inf), where=gram > -1.)
    joint = np.clip(alpha - 2*owens_t(z, np.sqrt(ratio)), 0., alpha)
    np.fill_diagonal(joint, alpha)
    variance = (joint-alpha**2).sum()/n**2
    return dict(n_active=len(u), alpha=float(alpha), gaussian_threshold=float(z),
                gaussian_power_ceiling=float(chi2.sf(z*z, v.shape[1])),
                fixed_rows_fpr_key_sd=math.sqrt(max(0., float(variance))),
                independent_keys_sd=math.sqrt(len(u)*alpha*(1-alpha))/n)


def local_terms(s, covariance, v):
    r = s[:, :, None]*s[:, None, :] - covariance
    return dict(information=np.trace(covariance, axis1=1, axis2=2),
                first=np.sum(s*v, axis=-1),
                second=np.einsum("bi,bij,bj->b", v, r, v),
                abstention=np.trace(r, axis1=1, axis2=2)*(~np.any(v, axis=-1)),
                active=np.any(v, axis=-1).astype(float))


def power(means, alpha, law):
    if law == "gaussian":
        threshold = float(norm.isf(alpha))
        first = float(norm.pdf(threshold))
        diff = threshold*first
        other = alpha
    elif law == "sphere3":
        x = 1 - 2*alpha
        threshold = math.sqrt(3)*x
        first = math.sqrt(3)*(1-x*x)/4
        diff = threshold*first
        other = alpha-diff/3
    else:
        raise ValueError("Unknown law")
    info = means["information"]
    if info <= 0:
        raise ValueError("Undefined information-normalized response")
    delta = .01/math.sqrt(info)
    baseline = alpha*means["active"]
    d1 = first*means["first"]
    d2 = diff*means["second"] - other*means["abstention"]
    return dict(threshold=threshold, baseline=baseline, first=d1, second=d2,
                first_per_sqrt_2kl=d1/math.sqrt(info), delta_local=delta,
                quadratic_local=baseline+delta*d1+.5*delta*delta*d2)


def describe(s, covariance, w):
    v = directions(w)
    if v.shape[1] != 3:
        raise ValueError("This preregistration uses three directions")
    terms = local_terms(s, covariance, v)
    means = {k: float(a.mean()) for k, a in terms.items()}
    eta = means["first"]/math.sqrt(means["information"])
    count = int(terms["active"].sum())
    mean_cosine = None if count < 2 else float(
        (np.square(v.sum(axis=0)).sum()-count)/(count*(count-1)))
    result = dict(n=len(s), terms=means, eta=eta, mean_cosine=mean_cosine,
                  mean_direction_norm=float(np.linalg.norm(v.mean(axis=0))), levels={})
    for alpha in LEVELS:
        result["levels"][str(alpha)] = dict(
            geometry=geometry(v, alpha), gaussian=power(means, alpha, "gaussian"),
            sphere3=power(means, alpha, "sphere3"))
    return result, terms


def groups(s, covariance, w, size=12):
    if len(w) != 4*size:
        raise ValueError("Expected 4 disjoint groups")
    def totals(x):
        return x.reshape(4, size, *x.shape[1:]).sum(axis=1)
    ws = totals(w)
    external_means = (ws.sum(axis=0)-ws)/(3*size)
    ss, cc = totals(s), totals(covariance)
    return dict(raw=describe(ss, cc, ws)[0], centered=describe(ss, cc, ws-size*external_means)[0])


def bootstrap(primary):
    n = len(primary["h2"]["first"])
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT, n))
    draws = {}
    for name in METHODS:
        parts = primary[name]
        denom = np.sqrt(parts["information"][idx].mean(axis=-1))
        draws[name] = np.divide(parts["first"][idx].mean(axis=-1), denom,
                                out=np.full_like(denom, np.nan), where=denom > 0)
    valid = np.isfinite(np.array(list(draws.values()))).all(axis=0)
    if not valid.any():
        raise ValueError("No bootstrap resamples with finite sensitivity")
    draws["h2_minus_best"] = draws["h2"] - np.maximum(draws["one_way"], draws["unigram"])
    return dict(boot=BOOT, seed=BOOT_SEED, skipped=int((~valid).sum()),
                ci95={m: np.quantile(a[valid], [.025, .975]).tolist() for m, a in draws.items()})


def run(args):
    manifest, trace_path, tok, sources, texts = inputs(args.run, args.tokenizer, args.calibration)
    forecast = json.loads(args.forecast.read_text())
    if (digest(args.translations) != forecast["translations_sha256"]
            or manifest["trace_sha256"] != forecast["trace_sha256"]
            or manifest["table_sha256"] != forecast["table_sha256"]
            or digest(args.tables) != manifest["table_sha256"]
            or forecast["seed_keys"] != list(SEEDS)):
        raise ValueError("Use the clean H2d translations and tables")
    rows = json.loads(args.translations.read_text())["rows"]
    if [r["source"] for r in rows] != sources or [r["en"] for r in rows] != texts:
        raise ValueError("Source order mismatch")
    for row in rows:
        row["cut"] = delete_words(row["en"], row["source"])
    with np.load(args.tables, allow_pickle=False) as data:
        tables = dict(data)
    with np.load(trace_path, allow_pickle=False) as data:
        ids = data["ids"]
        steps = [tuple(data[f"t{j}_{k}"] for k in (1, 2, 3)) for j in range(int(data["steps"]))]
    result = dict(forecast_sha256=digest(args.forecast), trace_sha256=manifest["trace_sha256"],
                  rank=len(SEEDS), seeds=SEEDS, methods={})
    primary = {}
    for method in METHODS:
        columns = []
        scores = {name: [] for name in VIEWS}
        for key in SEEDS:
            mark = Mark(method, key, tables, tok)
            columns.append(mark.bias(1.).numpy())
            for name in VIEWS:
                w, _ = mark.score([r[name] for r in rows], "de" if name == "de" else "en")
                scores[name].append(w)
        s, c = path_features(ids, steps, np.stack(columns, axis=1))
        differences = []
        for j, key in enumerate(SEEDS):
            ref = forecast["diagnostics"][f"{method}-{key}"]
            differences.extend([abs(s[:, j].mean()*math.sqrt(3)-ref["mean_s"]),
                                abs(s[:, j].var(ddof=1)*3-ref["var_s"]),
                                abs(c[:, j, j].mean()*3-ref["information"])])
        if max(differences) > 1e-8:
            raise ValueError("Directional moments differ from H2d")
        views = dict(max_moment_error=float(max(differences)))
        for name in VIEWS:
            w = np.stack(scores[name], axis=1)
            views[name], terms = describe(s, c, w)
            views[name]["groups"] = groups(s, c, w)
            if name == "de":
                primary[method] = terms
        result["methods"][method] = views
    result["de_bootstrap"] = bootstrap(primary)
    estimates = {m: v["de"]["eta"] for m, v in result["methods"].items()}
    gain = estimates["h2"]-max(estimates["unigram"], estimates["one_way"])
    response_ok = estimates["h2"] >= .25 and gain >= .10 and result["de_bootstrap"]["ci95"]["h2_minus_best"][0] > 0
    practical = all(x["geometry"]["gaussian_power_ceiling"] >= .5
                    for x in result["methods"]["h2"]["de"]["levels"].values())
    result["decision"] = dict(eta=estimates, gain=gain, local_response_gate=response_ok,
                               gaussian_rank_gate=practical)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--forecast", type=Path, default=Path(__file__).with_name("forecast.json"))
    for name in ("run", "tables", "tokenizer", "translations", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new report name")
    report = run(args)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["decision"], report["de_bootstrap"], flush=True)
