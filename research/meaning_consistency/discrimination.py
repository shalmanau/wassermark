"""Descriptive Qwen concordance including a within-original-sentence estimate."""
from collections import defaultdict
from statistics import median, mean

from .ranking import METHODS, POOLS, components, ranks


def auc(rows, key, approved):
    p=sum(approved[r['id']] for r in rows)
    n=len(rows)-p
    if not p or not n:
        return None
    ranking=ranks(rows,key)
    losses=sum(v for k,v in ranking.items() if approved[k])-p*(p+1)/2
    return 1-losses/(p*n)


def compare_class(rows):
    approved={r['id']:r['same']>0 for r in rows.values()}
    output=[]
    for pool in POOLS:
        scores=components(rows.values(),pool)
        by_source=defaultdict(list)
        for z in scores:
            by_source[rows[z['id']]['sid']].append(z)
        for key in ('a','b','c','d','gap_u','gap_v',*METHODS):
            yes=[r[key] for r in scores if approved[r['id']]]
            no=[r[key] for r in scores if not approved[r['id']]]
            within=[q for group in by_source.values() if (q:=auc(group,key,approved)) is not None]
            output.append(dict(pool=pool,measure=key,approved=len(yes),rejected=len(no),
                               yes_median=round(median(yes),6) if yes else '',
                               no_median=round(median(no),6) if no else '',
                               auc=round(auc(scores,key,approved),6) if yes and no else '',sources=len(within),
                               within_source_auc=round(mean(within),6) if within else ''))
    return output
