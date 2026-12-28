"""T3: same six saved Fast-v2 traces. No fresh language-model generations."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.clock_race.frozen import versions
from research.prose_race.context_fast import frozen_visible
from .sanity import tail
from wassermark.clock_race import Classes, ClockRace, ClockSampler
from wassermark.count_mark import CountMark,Certificate
from wassermark.count_tilt import Step,TiltSampler,base_distributions
from wassermark.joint import EDITOR
from wassermark.prose_token import ProseToken
from wassermark.wordcode import words

DRAWS=128
SEED=952731
ARMS={'clock':(None,None),'forecast':('forecast',5),'next':('next',5),
      'zero':('zero',5),'oracle':('oracle',5),'fixed':('fixed',5),'fixed_half':('fixed',2),
      'forecast_half':('forecast',2)}
ALPHAS=(.01,.001,.01*(1-EDITOR)/4)


def prepare(cls,path,ref):
    d=frozen_visible(path,ref)
    prob=d.distribution(.9,64)
    order=np.argsort(d.steps,kind='stable')
    steps=[Step(cls,prob[i],d.ids[i]) for i in order]
    future=base_distributions([s.mass for s in steps])
    regret=d.raw[:,:1]-d.raw
    return steps,future,order,np.where(np.isfinite(regret),regret,0.)


def trial(cert,data,frequencies,num,j,arm):
    cls=cert.classes
    steps,future,order,regret=data
    field,rng,edits=[np.random.default_rng(s) for s in np.random.SeedSequence([SEED,num,j]).spawn(3)]
    method,denom=ARMS[arm]
    key,wrong=field.bytes(32),field.bytes(32)
    if method:
        reader=CountMark(cls,key,denom)
        wrong_reader=CountMark(cls,wrong,denom)
        s=TiltSampler(reader,rng,frequencies,method=method)
    else:
        reader=ClockRace(cls,key)
        wrong_reader=ClockRace(cls,wrong)
        s=ClockSampler(reader,rng)
    output=[None]*len(steps)
    total_kl=cost=rare=0.
    start=time.process_time()
    for i,step in enumerate(steps):
        pos=order[i]
        p=step.p
        if method:
            tilted,kl,_=s.probabilities(step,future[i] if method=='oracle' else None)
            assert abs(float(tilted.sum())-1)<1.e-10
            if method!='fixed' and kl>.200000001:
                raise RuntimeError('KL budget exceeded')
            total_kl+=kl
            t=s.choose(step,tilted)
        else:
            t=s.draw(p,step.ids)
            tilted=p  # theoretical expectation over keys, not a per-key KL
        output[pos]=t
        cost+=float((tilted-p)@regret[pos])
        rare+=float(tilted[regret[pos]>np.log(10)].sum())
    elapsed=time.process_time()-start
    text=cls.tok.decode(output,skip_special_tokens=False)
    read=time.process_time()
    bound=cert.check(reader,text)
    elapsed_read=time.process_time()-read
    clean,typed,_,_,forced,drop=versions(cls.tok,text,edits)
    p=tail(reader,clean)
    if p!=tail(reader,typed) or p>bound['p']+1.e-12:
        raise RuntimeError('inconsistent detector')
    clean_hist=cls.histogram(text)
    scores=dict(clean=p,forced=tail(reader,forced),drop10=tail(reader,drop),
          wrong=tail(wrong_reader,clean),delete=bound['deletion'],
          **{f'sub{k}':v for k,v in bound['replace'].items()},
          **{f'ins{k}':v for k,v in bound['insert'].items()})
    n=len(steps)
    details=dict(n=n,words=len(words(text)),kl=total_kl/n,extra_regret=cost/n,rare=rare/n,
              written=s.counts.total(),read=clean_hist.total(),common=(s.counts&clean_hist).total(),
              sampler_ms=1000*elapsed,bound_ms=1000*elapsed_read)
    return details,scores


def aggregate(trials):
    stats={}
    for arm in ARMS:
        values=[e[arm] for group in trials for e in group]
        stats[arm]=dict(mean={k:float(np.mean([d[k] for d,s in values])) for k in values[0][0]},
              median_bound_ms=float(np.median([d['bound_ms'] for d,s in values])),
              median_draw_ms=float(np.median([d['sampler_ms'] for d,s in values])))
        if arm=='clock':
            stats[arm]['mean']['kl']=None
    levels={}
    for alpha in ALPHAS:
        report=levels[str(alpha)]={}
        for arm in ARMS:
            samples=[[r[arm][1] for r in group] for group in trials]
            keys=list(samples[0][0])
            hits={k:np.array([[v[k]<=alpha for v in group] for group in samples]) for k in keys}
            if np.any(hits['sub6']&~hits['forced']):
                raise ValueError('certified hit lost under forced change')
            report[arm]=dict(hits={k:int(v.sum()) for k,v in hits.items()},
                 retained=int((hits['forced']&hits['clean']).sum()),
                 by_source={k:hits[k].sum(1).tolist() for k in ('clean','forced','sub6')})
    n=len(trials)*DRAWS
    m=levels['0.01']
    c=m['forecast']['hits']
    control=m['clock']['hits']
    current=m['next']['hits']
    df=(c['forced']-current['forced'])/n
    dc=(c['sub6']-current['sub6'])/n
    quality=stats['forecast']['mean']
    gate=dict(sub6=c['sub6']-control['sub6']>=.05*n,
              forced=c['forced']-control['forced']>=-.05*n,
              kl=quality['kl']<=.10,regret=quality['extra_regret']<=.10,
              forecast_gain=max(dc,df)>=.03 and min(dc,df)>-.03)
    return dict(n_trials=n,stats=stats,levels=levels,gate=gate)


def run(models,raw,counts,out):
    cls=Classes(ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok)
    cert=Certificate(cls)
    info=json.loads(counts.read_bytes())
    freq={c.encode():m/info['events'] for c,m in info.pop('counts').items()}
    assert abs(sum(freq.values())-1.)<1.e-10
    refs=json.loads((Path(__file__).parents[1]/'prose_race/fast_raw.json').read_text())['rows']
    checksums={}
    trials=[]
    for i,ref in enumerate(refs):
        path=raw/f"{ref['index']:02}-raw.npz"
        checksums[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        data=prepare(cls,path,ref)
        group=[{arm:trial(cert,data,freq,i,j,arm) for arm in ARMS} for j in range(DRAWS)]
        trials.append(group)
        print('completed',i+1,'of',len(refs),flush=True)
    stats=aggregate(trials)
    result=dict(seed=SEED,draws=DRAWS,hashes=checksums,frequency=info,
             counts_sha256=hashlib.sha256(counts.read_bytes()).hexdigest(),**stats)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['gate'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['models','raw','counts','out']:
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
