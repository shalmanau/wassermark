"""Registered S16sum erasures and secondary changes, with unchanged S16 controls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations, product
import json
from pathlib import Path
import time

import numpy as np

from wassermark import paired_examples as base
from . import reader

METHODS = ("Sum", "S16", "Full", "Inputs")
LEVELS = (.001, .01)
COPIES = ("clean", "omit_steps", "crossed", "omit_rates", "converted", "rounded", "severe")


def values(d, ids):
    domain = base.DOMAINS[d]
    u = domain.values(ids[0])
    v = domain.values(ids[1])
    return (*u, *v, u[2]+v[2])


def units(d):
    original = base.DOMAINS[d].display
    return (*original, *original, original[2])


def raw(d, ids, erase=(), change=None):
    labels = zip(values(d,ids), units(d), strict=True)
    words = [f"{n+int(i==change)} {unit}" for i,(n,unit) in enumerate(labels) if i not in erase]
    return ". ".join(words)+"."


def format_unit(n, unit):
    if n == 1 and unit == "hours":
        unit = "hour"
    return f"{n} {unit}"


CONVERT = (
    (("3.6", "km/h", 0), ("1", "seconds", 0), (".001", "km", 1)),
    (("1", "L/min", 0), ("1", "minutes", 0), (".001", "m³", 2)),
    ((".001", "kW", 1), ("1", "hours", 0), (".001", "kWh", 1)),
)


def transform(d, item, value, rounded):
    k = item%3 if item<6 else 2
    multiplier, unit, places = CONVERT[d][k]
    count = Decimal(value)*Decimal(multiplier)
    if rounded:
        if d == 0 and k == 1:
            count,unit = Decimal(value)/60,"minutes"
        approx = count.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
        if approx == 0:
            return format_unit(value, base.DOMAINS[d].display[k])
        count = approx
    printed = format(count,"f")
    if "." in printed:
        printed = printed.rstrip("0").rstrip(".")
    return format_unit(1 if printed=="1" else printed,unit)


def render(d, ids, style):
    if style not in COPIES:
        raise ValueError(style)
    if style in ("converted","rounded"):
        parts = [transform(d,i,n,style=="rounded") for i,n in enumerate(values(d,ids))]
    else:
        parts = [format_unit(n, unit) for n,unit in zip(values(d,ids), units(d), strict=True)]
    a,b,u,x,y,v,total = parts
    actor, act, unit, verb = (
        ("train", "travels", "distance", "covers"),
        ("pump", "runs", "volume", "delivers"),
        ("heater", "runs", "energy use", "consumes"),
    )[d]
    if style == "severe":
        return f"The {actor} {act} first at {a}, then at {x}. The total {unit} is {total}."
    if style == "omit_rates":
        return (f"The {actor} {verb} {u} in {b} and another {v} in {y}. "
                f"Adding these quantities gives a total {unit} of {total}.")
    if style == "crossed":
        return (f"The {actor} {verb} {u} while operating at {a}. It then {act} at {x} for {y}. "
                f"The total {unit} is {total}.")
    if style == "omit_steps":
        return (f"The {actor} {act} at {a} for {b} and then at {x} for {y}. "
                f"Multiplying each rate by its duration and adding the results gives {total} in total.")
    intro = ("Here are the measurements rounded separately for a rough estimate. "
             if style == "rounded" else "")
    return (intro + f"The {actor} {act} at {a} for {b} and {verb} {u}. "
            f"It then {act} at {x} for {y} and {verb} another {v}. "
            f"The total {unit} is {total}.")


def cases(d, ids):
    for k in range(7):
        yield "drop1", raw(d, ids, (k,))
        yield "replace", raw(d, ids, (), k)
    for i, j in combinations(range(7),2):
        yield "drop2", raw(d, ids, (i,j))
    for mode in COPIES:
        yield mode, render(d, ids, mode)


def messages():
    for seed, d, bits in product(range(631611,631635), range(3), (0,8,16)):
        key = base.key(seed)
        z = int(np.random.default_rng([631650,seed,d]).integers(65536))
        value = z%(1<<bits) if bits else None
        ids = base.select(d,key,bits,value)
        yield d,bits,value,key,ids


def evaluate():
    stats = defaultdict(Counter)
    timing = defaultdict(list)
    guard = defaultdict(list)
    histogram = Counter()
    start = time.process_time()
    for d,bits,value,key,ids in messages():
        truth = (base.DOMAINS[d].name,bits,value)
        for tag,text in cases(d,ids):
            for method in METHODS:
                t0 = time.process_time_ns()
                if method == "Sum":
                    result = reader.read(text, key, alpha=.01)
                else:
                    result = base.read(text, key, alpha=.01, method=method)
                dt = (time.process_time_ns()-t0)/1e6
                timing[method].append(dt)
                if method=="Sum" and tag in ("drop1","drop2","replace"):
                    guard[tag].append(result.count)
                    if tag=="drop2":
                        histogram[result.count] += 1
                for level in LEVELS:
                    pos = result.detected and result.p <= level
                    valid = pos and (result.domain,result.bits,result.value)==truth
                    answer = "correct" if valid else "wrong" if pos else "refuse"
                    for keyname in (f"{tag}/{method}/{level}",
                                    f"{tag}/{method}/{level}/{bits}",
                                    f"{tag}/{method}/{level}/{base.DOMAINS[d].name}"):
                        stats[keyname][answer] += 1
                        stats[keyname]["n"] += 1

    def accuracy(tag, method="Sum"):
        item = stats[f"{tag}/{method}/0.001"]
        return item["correct"]/item["n"]
    speed = {m:dict(zip(("median","p95","p99"), map(float,np.percentile(v[1:], [50,95,99]))))
             for m,v in timing.items()}
    difference = accuracy("drop2")-max(accuracy("drop2",m) for m in METHODS[1:])
    decisions = dict(clean=accuracy("clean")==1., drop1=accuracy("drop1")>=.99,
                     drop2=accuracy("drop2")>=.90, delta=difference>=.20,
                     correct_only=all(not stats[f"{t}/Sum/{a}"]["wrong"] for a in LEVELS
                                      for t in ("clean","drop1","drop2","replace")),
                     runtime=speed["Sum"]["median"]<=2 and speed["Sum"]["p95"]<=10)
    size = {}
    for domain in base.DOMAINS:
        multiplicities = Counter(domain.values(i)[2] for i in range(base.N))
        size[domain.name] = dict(unique=len(multiplicities), maximum=max(multiplicities.values()),
                                 triples_over8=sum(n for n in multiplicities.values() if n>8))
    return dict(results=stats, speed_ms=speed, number_of_candidates=dict(histogram),
                max_count={k:max(v) for k,v in guard.items()}, divisor_counts=size,
                delta=difference, gate=decisions, cpu_s=time.process_time()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    opt = parser.parse_args()
    report = evaluate()
    opt.out.write_text(json.dumps(report,indent=2, allow_nan=False)+"\n")
    for mode in ("drop1","drop2","replace",*COPIES):
        print(mode, [report["results"][f"{mode}/{m}/0.001"]["correct"] for m in METHODS])
    print(report["delta"],report["gate"],report["cpu_s"],flush=True)


if __name__ == "__main__":
    main()
