"""S97-J. Check the real U* and T* sentence boundaries before solving."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import time

from research.meaning_joint.codec import SEEDS
from wassermark.abstract_code import split
from .segments import quoted
from .data import PROJECT,sources
from .extended import evaluate,restrict
from .prepare import models
from .solver import Variant, blocks, parsed, solve
from .translations import configure

PAIR_LIMIT = 4096


def stable(groups,canonical):
    stats=Counter(groups=len(groups), options=sum(map(len,groups)))

    @lru_cache(maxsize=16384)
    def images(text):
        reverse=tuple(canonical.reverse(y) for y in parsed(text))
        step=tuple(canonical.translate(u) for u in reverse)
        return parsed(text),reverse,step

    def aligned(sequences):
        initial,reverse,step=sequences
        return (tuple(canonical.parse(' '.join(initial)))==initial and
                parsed(' '.join(reverse))==reverse and
                tuple(canonical.parse(' '.join(step)))==step)

    def valid_pair(a,b):
        return aligned(tuple(left+right for left,right in
                             zip(images(a.english),images(b.english),strict=True)))

    def combine(left,right):
        return Variant(left.english+' '+right.english,left.cost+right.cost)

    result=[]
    for group in groups:
        options=[v for v in group if aligned(images(v.english))]
        stats['single_rejected']+=len(group)-len(options)
        if result and options and result[-1]:
            previous=result[-1]
            n=len(previous)*len(options)
            if n>PAIR_LIMIT:
                stats['limit']=1
                return [[]],stats
            pairs=[(a,b) for a in previous for b in options if valid_pair(a,b)]
            stats['pairs']+=n
            if len(pairs)!=n:
                stats['rejected_pairs']+=n-len(pairs)
                stats['merged']+=1
                result.pop()
                options=[combine(a,b) for a,b in pairs]
        result.append(options)
    stats['empty']=sum(not row for row in result)
    stats['retained_groups']=len(result)
    return result,stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','root','storage','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--baseline',type=Path,default=PROJECT/'extended.json')
    parser.add_argument('--spaced-quotes',action='store_true')
    args=parser.parse_args()
    parse=quoted if args.spaced_quotes else split
    configure()
    start,cpu=time.perf_counter(),time.process_time()
    reference=json.loads(args.baseline.read_text())
    old={(r['id'],r['seed'],r['bits'],r['depth']):r for r in reference['records'] if r['mode']=='safe'}
    docs=sources(args.corpus)
    api=models(args.root,None,args.storage)
    before=api.metadata()
    records=[]
    for key,rows in docs.items():
        for depth in (4,8):
            canonical=api.canonical(depth,parse=parse)
            groups=restrict(blocks(rows,api.t),canonical)
            choices,stats=stable(groups,canonical)
            batch=[]
            for bits in (4,8):
                for seed in SEEDS:
                    r=solve(choices,canonical,'skip',seed,bits)
                    r.update(id=key,mode='safe',reader_mode='skip',depth=depth,boundary=stats)
                    batch.append(r)
            evaluate(rows,api,depth,batch,parse=parse)
            for r in batch:
                b=old[(key,r['seed'],r['bits'],depth)]
                comparative=Counter()
                for a,c in zip(b['masks'],r['masks'],strict=True):
                    comparative['lost']+=int(a>=0 and c<0)
                    comparative['added']+=int(a<0 and c>=0)
                    comparative['changed']+=int(a>=0 and c>=0 and a!=c)
                r['comparison']=comparative
            records.extend(batch)
            assert api.metadata()==before
            data=dict(records=records,meta=before,spaced_quotes=args.spaced_quotes,seconds=time.perf_counter()-start,
                      cpu_seconds=time.process_time()-cpu)
            args.output.write_text(json.dumps(data,separators=(',',':'))+'\n')
            print(key,depth,stats,sum(r['stats'].get('sent',0) for r in batch),
                  round(time.process_time()-cpu,2),flush=True)


if __name__=='__main__':
    main()
