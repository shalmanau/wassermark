"""Real English versions, segment MT, public boundary reading, and private review replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import process_time
import resource

import numpy as np

from .live_blind import HERE, dump
from .live_paths import segments, sources
from .live_write import choices, draw, packs
from .geometry import centered, unit, norm, critical, evaluate_batch, pvalue
from .run import SEEDS, ALPHAS, TRIALS, lengths, circle_cuts
from ..semantic_s47.circle import length, phases, TAU
from .limits import ranges, one_word, bound


def resize(raw, m, doc=0, seed=0, circle=False):
    """Fixed key addresses from both ends, with the centre assigned to the left."""
    count,n = raw.shape
    if m <= n:
        return np.concatenate((raw[:,:(m+1)//2],raw[:,n-m//2:]),axis=1)
    rng = np.random.default_rng([51004 if circle else 51003,doc,seed])
    for j in range(n+1,m+1):
        extra = rng.uniform(0.,TAU,(count,1)) if circle else rng.normal(size=(count,1))
        raw = np.c_[raw[:,:j//2],extra,raw[:,j//2:]]
    return raw


def hit(sizes, raw, alpha, circle=False):
    n = sizes.shape[1]
    if circle:
        thresholds = circle_cuts()
        if n not in thresholds:
            return np.zeros(len(raw),bool)
        return abs(np.exp(1j*(phases(sizes)-raw)).sum(axis=-1)) >= thresholds[n][ALPHAS.index(alpha)]
    if n < 3:
        return np.zeros(len(raw),bool)
    key = unit(centered(raw))
    v = centered(np.log(sizes))
    return (norm(v)>1e-12)&((key*v).sum(axis=-1) >= critical(n,alpha)*norm(v))


def merges(sizes,raw,alpha,circle=False):
    n = sizes.shape[1]
    u = resize(raw,n-1)
    rows = []
    for j in range(n-1):
        shifted = np.delete(sizes,j+1,axis=1)
        shifted[:,j] += sizes[:,j+1]
        rows.append(hit(shifted,u,alpha,circle))
    return np.stack(rows,axis=1)


def total(x):
    return int(np.sum(x))


def measure(chains, widths, mt, seed, doc):
    data = {}
    n = widths.shape[1]
    raw, angle = draw(doc,n,seed)
    full = unit(centered(raw))
    en, ew = lengths(chains)
    bounds = ranges(chains,en)
    dechains = [[mt[w] for w in path] for path in chains]
    de, dw = lengths(dechains)
    # Fail explicitly if a different MT revision changes segmentation, rather
    # than silently granting the reader an oracle for the original boundaries.
    for original, german in zip(chains,dechains,strict=True):
        if segments(" ".join(original)) != list(original) or segments(" ".join(german)) != german:
            raise ValueError("Public segmentation changed; re-register an analysis of this new corpus")
    for alpha in ALPHAS:
        tau = critical(n,alpha)
        summary = data[str(alpha)] = {}
        for method, ix in choices(chains,widths,raw,angle,alpha).items():
            circle = method == 'circle'
            key = angle if circle else raw
            a = (ew if method=='words' else en)[ix]
            b = (dw if method=='words' else de)[ix]
            origin = hit(a,key,alpha,circle)
            transfer = hit(b,key,alpha,circle)
            merge = merges(a,key,alpha,circle)
            result = dict(en=total(origin), de=total(transfer), both=total(origin&transfer),
                          merged_total=total(merge),merged_joint=total(merge&origin[:,None]),
                          merged_all_joint=total(merge.all(axis=1)&origin),
                          merged_trials=merge.size,issued=TRIALS,
                          words_total=total(ew[ix]), unique=int(len(set(ix))))
            if not circle:
                z = centered(np.log(np.stack((a,b),axis=1)))
                h,c = evaluate_batch(z,full,tau)
                assert np.array_equal(origin,h[:,0]) and np.array_equal(transfer,h[:,1])
                result['certified_de'] = total(c[:,1])
                if method=='words':
                    guaranteed = origin
                else:
                    guaranteed = one_word(a,[x[ix] for x in bounds],full,tau)
                    assert not (guaranteed&~origin).any()
                result['certified_one'] = total(guaranteed)
            summary[method] = result
    return data


def audit(folder):
    review, rewrite, ids = packs()
    if folder:
        grades = json.loads((folder/'coord'/'grades.json').read_text())
        output = {j:json.loads((folder/j/'output.json').read_text()) for j in rewrite}
        assert review == json.loads((folder/'coord'/'items.json').read_text())
        for j, submitted in rewrite.items():
            assert submitted == json.loads((folder/j/'items.json').read_text())
        dump(HERE/'whole.json',dict(grades=grades,output=output))
    else:
        stored = json.loads((HERE/'whole.json').read_text())
        grades, output = stored['grades'],stored['output']
    for j,d in rewrite.items():
        assert sorted(r['id'] for r in output[j]) == sorted(r['id'] for r in d)
    assert sorted(r['id'] for r in grades)==sorted(r['id'] for r in review['items'])
    grades = {r['id']:r['grade'] for r in grades}
    assert all(len(s)==4 and set(s)<=set('01') for s in grades.values())
    original = {r['id']:r['text'] for r in review['items']}
    changed = {r['id']:r['text'] for d in output.values() for r in d}
    rows = []
    for (doc,seed,method),i in sorted(ids.items()):
        s = segments(original[i])
        raw, _ = draw(doc,len(s),seed)
        p0 = pvalue([length(t) for t in s],raw[0])
        entry = dict(doc=doc, seed=seed, method=method, id=i, grade=grades[i], p=p0)
        if method=='radius':
            y = segments(changed[i])
            p1 = pvalue([length(t) for t in y],resize(raw,len(y),doc,seed)[0])
            entry.update(paraphrase_n=len(y),paraphrase_p=p1)
        rows.append(entry)
    return rows


def run(folder):
    mt = json.loads((HERE/'live_mt.json').read_text())['translations']
    docs = {}
    for doc,info,chains,widths in sources():
        if not chains:
            docs[doc]=dict(info,issued=0)
            continue
        en, _ = lengths(chains)
        results = {seed:measure(chains,widths,mt,seed,doc) for seed in SEEDS}
        docs[doc] = dict(info,limits={str(a):bound(en,a) for a in ALPHAS},runs=results)
        print(doc,docs[doc]['limits'])
        for a in ALPHAS:
            for name in ('radius','cosine','words','circle','fixed'):
                values=[results[seed][str(a)][name] for seed in SEEDS]
                totals={k:sum(r[k] for r in values) for k in values[0] if k!='unique'}
                print(a,name,totals)
    return dict(trials=TRIALS,seeds=SEEDS,docs=docs,audit=audit(folder))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,help='Only when importing new blind forms')
    parser.add_argument('--out',type=Path,default=HERE/'live_scores.json')
    args = parser.parse_args()
    t = process_time()
    dump(args.out,run(args.folder))
    print('CPU', process_time()-t,'maxRSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
