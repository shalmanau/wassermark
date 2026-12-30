"""Fixed arithmetic rankings on the two English trajectories and the S91 controls."""
from itertools import groupby

from .scores import assess

DIRECT = ('fwd','align','common','worst','nmt','total')
METHODS = DIRECT+('base','blend')
POOLS = ('all','different','signal')
BLIND = (('all','fwd'),('all','align'),('all','worst'),('all','common'),('all','blend'),('signal','blend'))


def ranks(rows, key):
    out={}
    pos=1
    ordered=sorted(rows,key=lambda x:(-x[key],x['id']))
    for _,equal in groupby(ordered,key=lambda x:x[key]):
        group=list(equal)
        avg=pos+(len(group)-1)/2
        for item in group:
            out[item['id']]=avg
        pos+=len(group)
    return out


def selected(rows,pool):
    if pool=='all':
        return list(rows)
    if pool=='different':
        return [r for r in rows if not r['exact']]
    if pool=='signal':
        return [r for r in rows if r['signal']]
    raise ValueError(f'Unknown pool {pool}')


def components(rows,pool):
    cohort = selected(rows,pool)
    scores = []
    for r in cohort:
        computed=assess(*(r[k] for k in ('a','b','c','d','nu','nv')))
        scores.append(dict(id=r['id'],fwd=r['fwd'],align=r['align'],**computed,
                           a=r['a'],b=r['b'],c=r['c'],d=r['d'],
                           gap_u=r['b']-r['a'],gap_v=r['c']-r['d']))
    a,b,c = (ranks(scores,key) for key in ('fwd','align','worst'))
    for z in scores:
        i = z['id']
        z.update(base=-(a[i]+b[i])/2,blend=-(a[i]+b[i]+c[i])/3)
    return scores


def order(rows,pool):
    scores = components(rows,pool)
    return {f:[z['id'] for z in sorted(scores,key=lambda r:(-r[f],r['id']))] for f in METHODS}


def human_groups(rows):
    rankings = {pool:order(rows.values(),pool) for pool in ('all','signal')}
    return {pool+'_'+key:rankings[pool][key] for pool,key in BLIND}
