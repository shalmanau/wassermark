"""T1 fixed-logit screen. Generated strings are not language quality evidence."""
from __future__ import annotations

import argparse

from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import betaincc, gammainc
from scipy.stats import binom

from research.clock_race.synthetic import histogram_scores
from research.diffusion.align import digest
from research.prose_race.availability import documents, verify
from research.prose_race.context_fast import frozen_visible
from wassermark.clock_race import Classes, ClockRace, ClockSampler
from wassermark.prose_token import ProseToken
from wassermark.wordcode import lexical_text

NAMES = ('C','F','L','F+L','Beta','Z-first','F-first','min1','min3','min5','Q')
VIEWS = ('ideal','clean','typed','reverse','delete','forced','drop10','wrong')
DRAWS = 64
SEED = 301223


@lru_cache(maxsize=1024)
def mixture(n):
    k = np.arange(1,n+1)
    return k, binom.pmf(k,n,.125), (1-.125)**n


def extra(next_times):
    if not len(next_times):
        return {k: 1. for k in NAMES[-4:]}
    u = -np.expm1(-np.sort(next_times))
    n = len(u)
    out = {'min'+str(m): float(betaincc(m,n-m+1,u[m-1])) if n>=m else 1.
           for m in (1,3,5)}
    q = -np.log(8*u[u<.125]).sum()
    k,pmf,atom = mixture(n)
    out['Q'] = min(1., float(atom + pmf @ gammainc(k,q)))
    return out


def statistics(reader, counts):
    c,f,l = reader.intervals(counts)
    s = histogram_scores(c,f,l) | extra(l)
    return [s[name] for name in NAMES]


def versions(tok, text, rng):
    words = lexical_text(text).split()
    if not words:
        return ['']*6
    i = int(rng.integers(len(words)))
    m = len(tok.encode(' '.join(words),add_special_tokens=False).ids)
    for w in ('perhaps','particularly','photosynthesis','it'):
        alt = ' '.join(words[:i]+[w]+words[i+1:])
        if len(tok.encode(alt,add_special_tokens=False).ids)!=m:
            break
    else:
        raise ValueError('no forced substitution')
    gone = set(rng.choice(len(words),max(1,round(len(words)*.1)),replace=False))
    return [text,'     '.join(words).upper(),' '.join(reversed(words)),
            ' '.join(words[:i]+words[i+1:]),alt,
            ' '.join(w for i,w in enumerate(words) if i not in gone)]


def trial(classes, d, p, source, repeat, shuffled):
    field, coins, perm, attack = [np.random.default_rng(s) for s in
        np.random.SeedSequence([SEED,source,repeat]).spawn(4)]
    race = ClockRace(classes,field.bytes(32))
    wrong = ClockRace(classes,field.bytes(32))
    sample = ClockSampler(race,coins)
    n = len(p)
    out = [None]*n
    order = perm.permutation(n) if shuffled else np.argsort(d.steps,kind='stable')
    start = time.process_time_ns()
    for pos in order:
        out[pos] = sample.draw(p[pos],d.ids[pos])
    sampled = time.process_time_ns()
    text = classes.tok.decode(out,skip_special_tokens=False)
    read = time.process_time_ns()
    public = race.detect(text)
    stop = time.process_time_ns()
    edits = [classes.histogram(s) for s in versions(classes.tok,text,attack)]
    clean = edits[0]
    scores = [statistics(race,c) for c in [sample.counts]+edits] + [statistics(wrong,clean)]
    if not np.isclose(public['p'],scores[1][NAMES.index('F+L')],rtol=1.e-10,atol=1.e-18):
        raise AssertionError('reader mismatch')
    return scores, dict(tokens=n, words=len(lexical_text(text).split()),
                       generated=sample.counts.total(), read=clean.total(), unique=len(clean),
                       common=(sample.counts & clean).total(), empty=int(not clean),
                       typed_diff=int(edits[1]!=clean), reversed_diff=int(edits[2]!=clean),
                       draw_ms=(sampled-start)/1.e6, detect_ms=(stop-read)/1.e6)


def evaluate(classes, docs, offset, shuffled=False):
    summaries, values = [], []
    for i,d in enumerate(docs):
        p = d.distribution(.9,64)
        batch = [trial(classes,d,p,offset+i,j,shuffled) for j in range(DRAWS)]
        values.append([a for a,_ in batch])
        summaries.extend(b for _,b in batch)
    v = np.asarray(values)
    if not np.isfinite(v).all() or v.min()<0 or v.max()>1:
        raise ArithmeticError('bad probability')
    results = {}
    for alpha in (.01,.001):
        hits = v<=alpha
        ji = NAMES.index('F+L')
        clean = hits[:,:,1,ji]
        results[str(alpha)] = dict(
            hits={view:dict(zip(NAMES,row.tolist(),strict=True))
                  for view,row in zip(VIEWS,hits.sum((0,1)),strict=True)},
            still_hit=dict(zip(VIEWS,(hits[:,:,:,ji]&clean[:,:,None]).sum((0,1)).tolist(),strict=True)),
            primary_by_source=hits[:,:,:,ji].sum(1).tolist(),
            F_by_source=hits[:,:,:,NAMES.index('F')].sum(1).tolist())
    details = dict(repeats=DRAWS,documents=len(docs),trials=len(v)*DRAWS,
              means={k:float(np.mean([r[k] for r in summaries])) for k in summaries[0]},
              median_detect_ms=float(np.median([r['detect_ms'] for r in summaries])),
              p95_detect_ms=float(np.quantile([r['detect_ms'] for r in summaries],.95)),
              levels=results)
    print(offset,shuffled,len(docs),results['0.01']['hits']['forced'],flush=True)
    return details


def run(tokenizer, trace, extended, out):
    tok = ProseToken(tokenizer,method='unigram',seed=0).tok
    classes = Classes(tok)
    checksums = {'trace':verify(trace),'tokenizer':digest(tokenizer)}
    reference = json.loads((Path(__file__).parent.parent/'prose_race/fast_raw.json').read_text())
    long = []
    for row in reference['rows']:
        path = extended/f"{row['index']:02}-raw.npz"
        checksums[path.name] = digest(path)
        long.append(frozen_visible(path,row))
    groups = {}
    for name, ds, offset, shuffled in [
            ('ar',documents(trace,'ar'),0,False),('fast',documents(trace,'fast'),24,False),
            ('long',long,48,False),('long_random',long,48,True)]:
        groups[name] = evaluate(classes,ds,offset,shuffled)
    data = dict(seed=SEED,sha256=checksums,views=VIEWS,tests=NAMES,groups=groups)
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['tokenizer','trace','extended','out']:
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
