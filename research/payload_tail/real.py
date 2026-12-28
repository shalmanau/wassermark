"""P9b. Evaluate all 17 contenders on matched Multi30K pilot item sets."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import process_time, process_time_ns

import numpy as np
from scipy.special import ndtr

from research.insertions.edits import plan, divide
from research.payload import canonical_controls as cc
from research.payload_tail import readers as r
from research.payload_tail.prepare_real import load, verify
from wassermark import live_mark as app
from wassermark.fractional import represent
from wassermark.payload import basis, rank_size

FIXED = (2027, 2039, 2053)
FRESH = 12
GROUPS = 67
METHODS = ("live", "rank17", "Q", "D", "Q_only", "D_only")
EDIT = ("delete", "base", "replace", "independent", "add")
VIEWS = ("C", "raw")
LANG = ("en", "de")
MISS, TIE, REFUSED, NA = 17, 18, 19, 20
ROWS = (r.M, r.K, 384)


def examples(canonical, raw):
    data = {}
    manifest = {}
    for name in VIEWS:
        matrices = []
        for lang in LANG:
            path = canonical / f"{lang}-C.npy" if name == "C" else raw / f"{lang}.npy"
            x = np.load(path, allow_pickle=False).reshape(-1,384)[:1005]
            if x.shape != (1005,384) or not np.isfinite(x).all():
                raise ValueError("unexpected embedding cache")
            manifest[f"{name}/{lang}"] = sha256(x.tobytes()).hexdigest()
            matrices.append(x)
        data[name] = divide(np.stack(matrices, axis=1))
    return data, manifest


def field(seed):
    return np.random.default_rng(seed).standard_normal(ROWS)


def pilot_code(hit):
    return [MISS if not hit.accepted(a) else (TIE if hit.ambiguous else hit.code) for a in r.A]


def direct_qd(x, book, cached, live):
    """Use one score for each carrier with exactly the same observed row order."""
    m = len(x)
    u = represent(x, "U")
    if u is None:
        raise ArithmeticError("live and new readers disagree on row rank")
    y = u @ book.transpose(0, 2, 1)
    fit, cal, _ = cached[m]
    score = r.score(y, fit)
    best = score.max(axis=0)
    codes = score.argmax(axis=0)
    ties = (score == best).sum(axis=0) > 1
    upper = np.array([len(cal) - np.searchsorted(v, b, side="left")
                      for v, b in zip(cal.T, best, strict=True)])
    p = r.M * (1 + upper) / (len(cal) + 1)
    only = [cc.Hit(min(1., probs), int(num), bool(t))
            for probs, num, t in zip(p, codes, ties, strict=True)]
    plus = [live if live.exact else cc.Hit(min(1., e.p + app.exact_probability(m)), e.code, e.ambiguous)
            for e in only]
    return plus + only


def read(x, book, cached):
    m = len(x)
    order = np.arange(m)
    result = np.full((len(METHODS), len(r.A)), REFUSED, dtype=np.int8)
    if m == 15:
        result[1] = NA
    start = process_time_ns()
    try:
        assignment = app._assignment(x, book)
    except app.MarkError:
        return result, np.full(3, np.nan)
    live = cc.from_app(app._decode(assignment, order))
    assigned = process_time_ns()
    qd = direct_qd(x, book, cached, live)
    evaluated = process_time_ns()
    rank = cc.rank17(x, book) if m != 15 else None
    ranked = process_time_ns()
    for i, hit in enumerate([live, rank, *qd]):
        if hit is not None:
            result[i] = pilot_code(hit)
    timing = np.array([assigned-start, evaluated-assigned,
                       ranked-evaluated if rank is not None else np.nan])/1.e6
    return result, timing


def check(cached):
    rng = np.random.default_rng(62417)
    errors = []
    for m in r.EDITS:
        verify(m, cached[m][1])
        x = rng.standard_normal((m, 384))
        b = field([62419, m])
        a = app._assignment(x, b)
        y = represent(x, "U") @ b.transpose(0,2,1)
        z = r.linear(y)
        np.testing.assert_allclose(z, a.scores, atol=1e-10)
        errors.append(float(np.max(abs(z-a.scores))))
        perm = rng.permutation(m)
        reordered = app._assignment(x[perm], b)
        np.testing.assert_array_equal(perm[reordered.orders], a.orders)
        assigned = x[a.orders[4]]
        hit, _ = read(assigned, b, cached)
        if not (hit[[0,2,3]] == 4).all():
            raise ArithmeticError("exact assignment did not dominate")
        trial = app._decode(a,np.arange(m))
        p = min(1., app.exact_probability(m)+1.-ndtr(z.max())**r.M)
        if not trial["exact"]:
            np.testing.assert_allclose(p, trial["p"], atol=1e-12)
        if m != 15:
            for t in (x, assigned):
                tables = basis(m) @ (represent(t,"U") @ b.transpose(0,2,1)).transpose(0,2,1)
                exact = cc.pick(cc.ranks(tables, prune=False), lambda r:r/rank_size(m))
                if pilot_code(exact) != pilot_code(cc.rank17(t,b)):
                    raise ArithmeticError("rank control disagrees")
    return {"max_linear_error":max(errors), "permutation_and_exact":True,
            "rank17_unpruned":True, "calibration_matched":True}


def trial(x, masks, book, target, negatives, cached):
    decisions = np.full((len(LANG), len(EDIT), 2, len(METHODS), len(r.A)), REFUSED, dtype=np.int8)
    decisions[:, EDIT.index("add"), :, 1, :] = NA
    timing = np.full((len(LANG), len(EDIT), 2, 3), np.nan)
    try:
        order = app._assignment(x[:12,0], book).orders[target]
    except app.MarkError:
        order = None
    for j, edit in enumerate(EDIT):
        null = negatives[j]
        marked = None if order is None else masks.apply(order[None], edit)[0]
        if marked is not None and not np.array_equal(np.sort(null), np.sort(marked)):
            raise ArithmeticError("mismatched physical item set")
        for a, ids in enumerate((null, marked)):
            if ids is None:
                continue
            for lang in range(2):
                decisions[lang,j,a], timing[lang,j,a] = read(x[ids,lang], book, cached)
    return decisions, timing


def run(canonical, raw, cache):
    cached = {m:load(cache, m) for m in r.EDITS}
    checks = check(cached)
    print("verified", checks, flush=True)
    data, manifest = examples(canonical, raw)
    masks = plan("val", GROUPS, 0)
    orders = np.broadcast_to(np.arange(12), (GROUPS, 12))
    negatives = [masks.apply(orders, edit) for edit in EDIT]
    chosen = np.random.default_rng(62423).permutation(np.arange(GROUPS)%r.M)
    fixed = [field(seed) for seed in FIXED]
    start = process_time()
    for name in VIEWS:
        for i, x in enumerate(data[name]):
            target = int(chosen[i])
            local = masks[i:i+1]
            neg = [a[i] for a in negatives]
            path = cache / f"{name}-{i}.npz"
            if path.exists():
                raise FileExistsError(path)
            books = fixed + [field([62429,j,i]) for j in range(FRESH)]
            records = [trial(x,local,b,target,neg,cached) for b in books]
            np.savez(path, decisions=np.stack([a for a,_ in records]),
                     timing=np.stack([b for _,b in records]), target=target)
            if (i+1)%10==0 or i+1==GROUPS:
                print(name, i+1, round(process_time()-start,1), flush=True)
    details = {"checks":checks,"cache_sha256":manifest,
               "setup_cpu_s":{m:cached[m][2] for m in r.EDITS},
               "runtime_cpu_s":process_time()-start}
    (cache/"run.json").write_text(json.dumps(details,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("canonical","raw","cache"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
