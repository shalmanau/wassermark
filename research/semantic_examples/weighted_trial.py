"""Reproduce the registered weighted-frequency and rounding screen for S13p."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import hashlib
from itertools import combinations, product
import json
from math import floor, log1p, prod
from pathlib import Path
import re
import time
import unicodedata

import numpy as np
from threadpoolctl import threadpool_limits

from wassermark.quantities import mentions

from .weighted import constraints, construct, solve, synchronous_exact
from .worlds import DOMAINS, N

FILES = {
    "train.json": "35b70c7cb1660c34d302bb932dfd3656ce3d05e8c982c797767fec31d7d1e0ba",
    "SVAMP.json": "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e",
}
# Units are expressed as base quantities per displayed item, e.g. seconds per hour.
ALT = (
    (("km/h", Fraction(5,18), 0), ("minutes",60,1), ("km",1000,1)),
    (("L/min",1,0), ("hours",3600,1), ("m³",1000,2)),
    (("kW",1000,2), ("hours",3600,0), ("kWh",1000,1)),
    (("meters",1,0), ("meters",1,0), ("ha",10000,2)),
    (("dollars",1,0), ("tickets",1,0), ("dollars",1,-1)),
    (("kg",1000,1), ("loaves",1,0), ("kg",1000,1)),
)
INTEGER = re.compile(r"(?<![\d.,/−-])(?:\d{1,3}(?:,\d{3})+|\d+)(?!\d|[.,/]\d)")
LIMITS = (1,4,16,256)
ALPHAS = (.01,.001)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def numbers(text):
    return {n for hit in INTEGER.finditer(text)
            if 1 <= (n := int(hit.group().replace(",", ""))) <= 60_000}


def frequencies(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FILES[path.name]:
            raise ValueError(f"{path.name} has an unexpected digest")
    seen, counts = set(), Counter()
    n = 0
    with path.open() as stream:
        if path.name == "train.json":
            records = (json.loads(line)["question"] for line in stream if line.strip())
        else:
            records = (" ".join((x["Body"],x["Question"])) for x in json.load(stream))
        for text in records:
            n += 1
            q = normalized(text)
            if q in seen:
                continue
            seen.add(q)
            counts.update(numbers(q))
    return counts, dict(rows=n, unique=len(seen), numbers=len(counts), inclusions=counts.total())


def weights(triples, freq):
    return {
        "uniform": [1 for _ in triples],
        "round5": [2**sum(n%5==0 for n in tri) for tri in triples],
        "aqua": [prod(1+freq[n] for n in tri) for tri in triples],
    }


def dec(value: Fraction) -> str:
    raw = format(Decimal(value.numerator)/Decimal(value.denominator), "f")
    if "." in raw:
        raw = raw.rstrip("0").rstrip(".")
    return raw


def quantity(d, j, k, rounded):
    """Return canonical quantity and independent English spelling."""
    domain = DOMAINS[d]
    tag, exact = domain.quantities(j)[k]
    if rounded:
        unit, factor, places = ALT[d][k]
        scale = Fraction(10)**places
        printed = floor(Fraction(exact, factor)*scale + Fraction(1,2))/scale
        if printed:
            return (tag, printed*factor), f"about {dec(printed)} {unit}"
    return (tag, exact), f"{domain.values(j)[k]} {domain.display[k]}"


def variants(d, j, edits):
    entries = [[quantity(d,j,k,flag) for flag in ((False,True) if edits else (False,))]
               for k in range(3)]
    for left,right in combinations(entries,2):
        for (u,s),(v,t) in product(left,right):
            yield tuple(sorted((u,v))), f"The quantities are {s} and {t}."


def supports(d, edits):
    return [frozenset(y for y,_ in variants(d,j,edits)) for j in range(N)]


def language(d, rng):
    checked = 0
    failed = Counter()
    for j in rng.integers(N,size=64).tolist():
        for y, text in variants(d,j,True):
            got = tuple(sorted(x for m in mentions(text) for x in m.quantities))
            checked += 1
            if got != y:
                failed[str(tuple(tag for tag,_ in y))] += 1
    return dict(checked=checked, errors=failed.total(), by_pair=dict(failed))


def metrics(triples, holdout):
    return {
        "heldout_log":np.array([sum(log1p(holdout[n]) for n in x)/3 for x in triples]),
        **{f"nonzero_{i}":np.array([sum(c!="0" for c in str(x[i])) for x in triples])
           for i in range(3)}
    }


def trial(path):
    start = time.process_time()
    train,train_stats = frequencies(path/"train.json")
    holdout,test_stats = frequencies(path/"SVAMP.json")
    data = {"train":train_stats, "holdout":test_stats, "domains":{}}
    seen_support = set()
    rng = np.random.default_rng(130417)
    for d, domain in enumerate(DOMAINS):
        tick = time.process_time()
        triples = [domain.values(j) for j in range(N)]
        samples = language(d,rng)
        exact = supports(d,False)
        all_cases = supports(d,True)
        union = set().union(*all_cases)
        if seen_support.intersection(union):
            raise AssertionError("domains overlap in observation space")
        seen_support.update(union)
        count = Counter(y for case in exact for y in case)
        if max(count.values()) != 1 or any(len(row)!=3 for row in exact):
            raise AssertionError("ambiguous exact observations")
        incidence = constraints(all_cases)
        r = max(map(len,all_cases))
        if r>12:
            raise AssertionError("unexpected number of observation types")
        summary = {
            "language":samples, "distinct_observations":len(union),
            "distinct_supports":incidence.shape[0],"max_edits":r,
            "max_multiplicity":int(np.diff(incidence.indptr).max()),
            "priors":{}
        }
        diagnostics = metrics(triples,holdout)
        stable = np.array([a == b for a,b in zip(exact,all_cases,strict=True)])
        summary["unchanged_scenarios"] = int(stable.sum())
        for prior, costs in weights(triples,train).items():
            pi = np.asarray(costs,dtype=float)/sum(costs)
            entry = {k:float(pi@v) for k,v in diagnostics.items()}
            entry["largest_probability"] = float(max(pi))
            entry["levels"] = {}
            for m, alpha in product(LIMITS, ALPHAS):
                clipped = np.minimum(pi, alpha/m)
                optimum = solve(pi, incidence, m, alpha)
                entry["levels"][f"{m}/{alpha}"] = dict(
                    exact=float(clipped.sum()), synchronous=synchronous_exact(pi,m,alpha),
                    exact_guarantee_on_all_edits=float(clipped@stable),
                    rounded=optimum.lower, dual=optimum.upper, max_risk=optimum.risk,
                    wrong_bound=min(1-optimum.lower, r*alpha*(m-1)/m),
                    wrong_independent=min(1-optimum.lower, alpha*(m-1)/m))
                if prior == "aqua" and (m,alpha) == (4,.01):
                    stage = time.process_time()
                    board, check = construct(incidence,costs,optimum,m,Fraction(1,100),
                                             200_000,130418+d)
                    check["cpu_s"] = time.process_time()-stage
                    check["sha256_i32le"] = hashlib.sha256(board.astype("<i4").tobytes()).hexdigest()
                    summary["construction"] = check
                    del board
            summary["priors"][prior] = entry
        summary["cpu_s"] = time.process_time()-tick
        data["domains"][domain.name] = summary
        print(domain.name, samples, summary["construction"], flush=True)
    records = list(data["domains"].values())
    n_good = sum(row["priors"]["aqua"]["heldout_log"] >
                 max(row["priors"][name]["heldout_log"] for name in ("uniform","round5"))
                 for row in records)
    mean_q = sum(row["priors"]["aqua"]["levels"]["4/0.01"]["rounded"] for row in records)/6
    data["gate"] = dict(heldout_wins=n_good, proxy_supported=n_good>=4, mean_q=mean_q,
                        text=all(row["language"]["errors"]==0 for row in records),
                        construction=all(row["construction"]["loss"]<=N/800000+1e-8 for row in records),
                        able=mean_q>=.8)
    data["cpu_s"] = time.process_time()-start
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus",type=Path)
    args = ap.parse_args()
    with threadpool_limits(1):
        output = trial(args.corpus)
    Path(__file__).with_name("weighted_trial.json").write_text(
        json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(output["gate"],output["cpu_s"])
