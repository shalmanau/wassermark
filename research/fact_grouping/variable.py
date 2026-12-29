"""Variable n at the writer; exactly the observed n at the reader."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import resource
from time import process_time

import numpy as np

from .geometry import centered, unit, norm, critical, cuts, signed_distance
from .live_blind import HERE, WIDTHS, data, check, dump
from .live_paths import allowed, segments
from .live_measure import hit, resize
from .run import SEEDS, ALPHAS, TRIALS, length
from .limits import bound


def legal_phrases(doc, draft, grades):
    return {(start,width):phrase for width,name in enumerate(WIDTHS,1)
            for start,phrase in enumerate(draft[name])
            if phrase and grades[doc,start,width]=='1111' and allowed(phrase)}


def grid(m, phrases, mt=None):
    """Filtering on availability of translations only for the restricted grid."""
    edges = dict(phrases)
    if mt is not None:
        edges = {k:v for k,v in edges.items() if v in mt}
    live = {}
    for n in range(5,min(m,12)+1):
        accepted = []
        for path in cuts(m,n):
            ids = [(int(a),int(b)-int(a)) for a,b in zip(path,path[1:])]
            if all(p in edges for p in ids):
                accepted.append([edges[p] for p in ids])
        if not accepted:
            continue
        def get_counts(phrase_list):
            if segments(" ".join(phrase_list)) != list(phrase_list):
                raise ValueError('Public segmentation is not exact')
            return [length(t) for t in phrase_list]
        source = np.array([get_counts(row) for row in accepted])
        if mt is not None:
            german = np.array([get_counts([mt[t] for t in row]) for row in accepted])
        else:
            german = None
        live[n] = source, german
    return live


def ceiling(lattice, alpha):
    tables = {n:dict(paths=len(sizes),**bound(sizes,alpha))
              for n,(sizes,_) in lattice.items()}
    caps = [c['hunter'] for c in tables.values()]
    return dict(by_size=tables,paths=sum(d['paths'] for d in tables.values()),
                independent=1.-math.prod(1.-c for c in caps),
                shared=min(1.,sum(caps)), independent_erasure=min(1.,alpha*sum(caps)))


def keys(doc, seed, shared):
    if shared:
        full = np.random.default_rng([51031,doc,seed]).normal(size=(TRIALS,12))
        return {n:resize(full,n) for n in range(4,13)}
    return {n:np.random.default_rng([51030,doc,seed,n]).normal(size=(TRIALS,n))
            for n in range(4,13)}


def sample(lattice, raw, alpha):
    # Every length produces exactly one nominee, based only on its own key.
    distance, hits = [], []
    ordered = sorted(lattice)
    rows = np.arange(TRIALS)
    if not ordered:
        return dict(n=[], issued=0, en=0, selected={}, erased_avg=0., erased_all=0)
    for n in ordered:
        s,t = lattice[n]
        v = centered(np.log(s))
        key = unit(centered(raw[n]))
        z = key @ v.T
        gap = signed_distance(z,norm(v)[None,:],critical(n,alpha))
        rank = gap.argmax(axis=1)
        distance.append(gap[rows,rank])
        chosen = s[rank]
        init = hit(chosen,raw[n],alpha)
        if not np.array_equal(init, distance[-1]>=0):
            raise ArithmeticError('Degenerate path or rounding at the boundary')
        acc = dict(en=init)
        if t is not None:
            acc['de'] = hit(t[rank],raw[n],alpha)
            acc['both'] = init & acc['de']
        erase = np.stack([hit(np.delete(chosen,j,axis=1), raw[n-1], alpha)
                          for j in range(n)],axis=1)
        acc['erased_avg'] = init * erase.mean(axis=1)
        acc['erased_all'] = init & erase.all(axis=1)
        hits.append(acc)
    ix = np.stack(distance,axis=1).argmax(axis=1)
    result = dict(n=ordered,issued=TRIALS,
                  selected={n:int((ix==j).sum()) for j,n in enumerate(ordered)},
                  at_size={n:int(item['en'].sum()) for n,item in zip(ordered,hits,strict=True)})
    for name in hits[0]:
        field = np.stack([item[name] for item in hits],axis=1)[rows,ix]
        result[name] = float(field.sum()) if name=='erased_avg' else int(field.sum())
    assert result['en']==int(np.any(np.stack([v['en'] for v in hits]),axis=0).sum())
    return result


def perform(doc, fixed_n, lattice):
    results = {}
    for a in ALPHAS:
        out = dict(bounds=ceiling(lattice,a))
        for mode in ('independent','shared','fixed'):
            actual = lattice if mode!='fixed' else {fixed_n:lattice[fixed_n]}
            runs = [sample(actual,keys(doc,seed,mode=='shared'),a) for seed in SEEDS]
            metrics = {k:sum(r[k] for r in runs) for k in ('en','erased_avg','erased_all','de','both')
                       if k in runs[0]}
            out[mode] = dict(metrics=metrics,runs=runs)
        results[str(a)] = out
    return results


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('--out',type=Path, default=HERE/'variable.json')
    args=arg.parse_args()
    t=process_time()
    votes, grades=check(json.loads((HERE/'live_reviews.json').read_text()))
    mt=json.loads((HERE/'live_mt.json').read_text())['translations']
    docs={}
    for doc, draft in data().items():
        assert votes[doc] >= 2
        m = len(draft['facts'])
        f = max(6,(m+1)//2)
        edges=legal_phrases(doc,draft,grades)
        full = grid(m,edges)
        translated = grid(m,edges,mt)
        short = {n:{str(a):ceiling(grid(n,edges),a) for a in ALPHAS} for n in (6,8,10)}
        result = dict(m=m,fixed=f,short=short,full=perform(doc,f,full),
                      translated=perform(doc,f,translated))
        docs[doc]=result
        print(doc,{n:len(item[0]) for n,item in full.items()},
              {n:len(item[0]) for n,item in translated.items()})
        for name in ('full','translated'):
            print(name,result[name]['0.01']['bounds'])
            for mode in ('independent','shared','fixed'):
                print(mode,result[name]['0.01'][mode]['metrics'])
    dump(args.out,dict(trials=TRIALS,seeds=SEEDS,docs=docs))
    print('CPU',process_time()-t,'maxRSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main()
