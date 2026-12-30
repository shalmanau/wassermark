"""S97-Q. Pivot writing given fixed S89 T5 or assistant variants, no new model calls."""
import argparse
from collections import Counter
import json
from math import prod
from pathlib import Path
import time

import numpy as np

from research.meaning_joint.codec import LOW,SEEDS,choices,words
from research.meaning_joint.prepare import tidy
from research.meaning_prior.prepare import load_corpus
from wassermark.abstract_code import split
from .data import PROJECT,cached,sources
from .reader import Canonical
from .solver import blocks,surface
from .symbol import MAX_WIDTH,PROFILES,SymbolReader,offset,signature

INF = 1<<60


def profiles(corpus):
    docs=sources(corpus)
    articles={r['id']:r for r in load_corpus(corpus)}
    baseline=json.loads((PROJECT.parent/'meaning_joint'/'joint.json').read_text())
    prior={r['id']:r for r in baseline['articles']}
    for key,rows in docs.items():
        doc=articles[key]
        old=prior[key]
        assert all(tidy(a)==r[0] for a,r in zip(doc['sentences'],rows,strict=True))
        good=set(old['facts']) & set(old['language'])
        for pool in ('free','guarded'):
            available=set(old['pools'][pool]['summary']['positions'])
            if pool=='guarded':
                assert available & good == set(old['pools']['vetted']['summary']['positions'])
            for filter_quality in (False,True):
                selected=available & good if filter_quality else available
                alternatives=[[r[0],tidy(doc['rephrase'][i])] if i+1 in selected else [r[0]]
                              for i,r in enumerate(rows)]
                name=pool+'_approved' if filter_quality else pool
                yield key,name,alternatives,good
        yield key,'one',[r[:2] for r in rows],None
        yield key,'full',rows,None


def best(groups,seed):
    """Minimise once at the widest projection. Minimise over discarded high bits later."""
    options=[]
    for group in groups:
        tags={}
        for v in group:
            number=signature(words(v.english),seed)
            tags[number]=min(tags.get(number,INF),v.cost)
        options.append(tags)
    dp=np.full(1<<MAX_WIDTH, INF,dtype=np.int64)
    if prod(map(len,options))<=1<<15:
        states,costs=np.zeros(1,dtype=np.int64),np.zeros(1,dtype=np.int64)
        for row in options:
            states=np.concatenate([states^tag for tag in row])
            costs=np.concatenate([costs+cost for cost in row.values()])
        np.minimum.at(dp,states,costs)
    else:
        dp[0]=0
        all_states=np.arange(1<<MAX_WIDTH,dtype=np.int64)
        for row in options:
            new=np.full_like(dp,INF)
            for tag,cost in row.items():
                np.minimum(new,dp[all_states^tag]+cost,out=new)
            dp=new
    return dp


def mark(answer):
    return '..' if answer is None else f'{answer:02x}'


def inspect(key,name,rows,good,canonical,seed,dp,bits,check):
    width=bits+check
    reduced=dp.reshape(-1,1<<width).min(axis=0)
    reader=SymbolReader(canonical,seed,bits,check)
    codes,quality=[],[]
    trace={'clean':[],'mt':[]}
    counts=Counter()
    for target in range(1<<bits):
        cost=int(reduced[offset(seed,width)^target])
        if cost>=INF:
            codes.append(-1)
            quality.append('-')
            counts['sender_refusal']+=1
            for values in trace.values():
                values.append('--')
            continue
        code=cost&LOW
        codes.append(code)
        changed={i+1 for i,j in enumerate(choices(code)) if j}
        ok=None if good is None else changed<=good
        quality.append('?' if ok is None else '+' if ok else 'x')
        counts['sent']+=1
        counts['edits']+=len(changed)
        counts['unchanged']+=int(not changed)
        text=surface(rows,code)
        try:
            translated=' '.join(canonical.translate(s) for s in split(text))
            a,b=reader(text),reader(translated)
            trace['clean'].append(mark(a))
            trace['mt'].append(mark(b))
            counts['clean']+=int(a==target)
            counts['mt']+=int(b==target)
            counts['pair']+=int(a==b==target)
            counts['approved_pair']+=int(ok is True and a==b==target)
        except KeyError:
            counts['boundary_failure']+=1
            for values in trace.values():
                values.append('!!')
    return dict(id=key,pool=name,seed=seed,bits=bits,check=check,
                slots=sum(len(r)>1 for r in rows),combinations=prod(map(len,rows)),
                reachable=int(np.count_nonzero(reduced<INF)),masks=codes,counts=counts,
                trace={ch:''.join(vals) for ch,vals in trace.items()},quality=''.join(quality))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','root','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    start,cpu=time.perf_counter(),time.process_time()
    table=cached(args.root,'mt')
    canonical=Canonical(table.__getitem__,None)
    base=json.loads((PROJECT/'plain.json').read_text())
    ref={(r['id'],r['seed'],r['bits']):r['masks'] for r in base['records']}
    result=[]
    for key,name,rows,good in profiles(args.corpus):
        groups=blocks(rows,canonical.translate)
        for seed in SEEDS:
            dp=best(groups,seed)
            for bits,check in PROFILES:
                record=inspect(key,name,rows,good,canonical,seed,dp,bits,check)
                if name=='full' and bits in (4,8) and check==7:
                    assert record['masks']==ref[(key,seed,bits)]
                result.append(record)
        print(key,name,round(time.process_time()-cpu,3),flush=True)
        args.output.write_text(json.dumps(dict(records=result,seconds=time.perf_counter()-start,
                                               cpu_seconds=time.process_time()-cpu),separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
