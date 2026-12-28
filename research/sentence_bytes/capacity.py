"""Exact payload cardinality and conditional shift coverage, before certification."""
from collections import Counter
import gc
import math
from statistics import mean

import numpy as np

from wassermark.word_payload import BinaryBasis
from wassermark.wordcode import MIN_WORDS, words
from .common import FOLDER, NAMES, PROFILES, SEEDS, cpu, dump, key, reader, source, times


def expected(dim, bits):
    prob = [1.]+[0.]*bits
    for _ in range(dim):
        result = [0.]*(bits+1)
        for i,p in enumerate(prob):
            stay = 2.**(i-bits)
            result[i] += p*stay
            if i < bits:
                result[i+1] += p*(1-stay)
        prob = result
    return sum(i*p for i,p in enumerate(prob))


def source_data(rows):
    sizes, dims, counts = [], [], []
    for row in rows:
        counts.append(sum(min(len(words(p.first)),len(words(p.other))) for p in row))
        basis = BinaryBasis()
        ids = {}
        free = 0
        for j,p in enumerate(row):
            a,b = words(p.first),words(p.other)
            free += int(a != b)
            x = 0
            for w in a+b:
                x ^= 1 << ids.setdefault(w,len(ids))
            basis.add(x,j)
        dims.append(basis.rank)
        sizes.append(free)
    # This proves the word-count check for every lexical combination.
    assert sum(counts)-max(counts) >= MIN_WORDS
    ball = 1+sum((1<<x)-1 for x in sizes)
    return dict(n=len(rows),n_columns=sum(map(len,rows)),slots=sizes,free=sum(sizes),
                min_words_after_loss=sum(counts)-max(counts),dims=dims,rank_bound=sum(dims),
                before_sum={s:sum(expected(x,s) for x in dims) for s in (5,8)},
                product_64_fraction_bound=min(1.,.001 * math.ldexp(1.,sum(sizes)-64)/ball),
                product_ball=ball)


def observation(r,p,size):
    bits = size*8
    width = r.widths[{0:0,1:0,2:1,3:2,4:2,5:3,6:3,7:3,8:3}[size]]
    rank = p.rank(bits)
    allowed = r.rank_limit(p.n) >= width
    count,us = cpu(p.available,size)
    assert 0 <= count <= 1 << bits
    assert rank < width or count == 1 << bits
    return dict(width=width,rank=rank,allowed=allowed,available=count,
                fraction=count/(1<<bits),shift_mean=2.**(rank-width) if allowed else 0.,
                count_us=us)


def coverage(profile,rows,keys):
    stats = {name:{size:[] for size in (4,8)} for name in NAMES}
    for j,k in enumerate(keys):
        r = reader(profile,k)
        for name,src in rows.items():
            p = r.prepare(src)
            for size,s in stats[name].items():
                s.append(observation(r,p,size))
        if (j+1) % 32 == 0:
            gc.collect()
    table = {}
    for name in NAMES:
        table[name] = t = {}
        for size,v in stats[name].items():
            ranks = Counter(x["rank"] for x in v)
            t[size] = dict(n=len(keys),width=v[0]["width"],mean_rank=mean(x["rank"] for x in v),
                           ranks=dict(sorted(ranks.items())),allowed=sum(x["allowed"] for x in v),
                           all_values=sum(x["fraction"]==1 for x in v),
                           zero_values=sum(x["available"]==0 for x in v),
                           mean_fraction=mean(x["fraction"] for x in v),
                           shift_mean=mean(x["shift_mean"] for x in v),
                           timing=times([x["count_us"] for x in v]))
        print(profile,name,*(f"{size}B={x['all_values']}/{len(keys)} ({x['mean_fraction']:.8f})"
                             for size,x in t.items()),flush=True)
    return table


def primary(profile,rows,alpha):
    table = {name:{} for name in NAMES}
    for seed in SEEDS:
        r = reader(profile,key(seed),alpha)
        for name,src in rows.items():
            p,us = cpu(r.prepare,src)
            sizes = {k:observation(r,p,k) for k in range(9)}
            table[name][seed] = dict(limit=r.rank_limit(len(src)),widths=r.widths,
                                     budget=r.false_alarm,local=r.fee(len(src)),
                                     prepare_us=us,sizes=sizes)
            print(profile,alpha,name,seed,"; ".join(
                f"{8*k}: {sizes[k]['rank']}/{sizes[k]['width']} = {sizes[k]['fraction']:.8f}"
                for k in (4,8)),flush=True)
    return table


def main():
    rows = {name:source(name)[0] for name in NAMES}
    data = {name:source_data(src) for name,src in rows.items()}
    for name,d in data.items():
        print(name,d,flush=True)
    main = {f"{profile}-{a}":primary(profile,rows,a)
            for a in (.001,.01) for profile in PROFILES}
    dump(FOLDER/"primary.json",dict(material=data,profiles=main))
    rng = np.random.default_rng(85401)
    keys = [rng.bytes(44) for _ in range(256)]
    full = {p:coverage(p,rows,keys) for p in PROFILES}
    dump(FOLDER/"capacity.json",dict(seed=85401,independent=full))


if __name__ == "__main__":
    main()
