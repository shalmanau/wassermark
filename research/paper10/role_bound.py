"""Independent finite check of the extension in ORDER_THEORY, including interleavings."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product, permutations
from pathlib import Path

from . import align, ordered, role_enum


def choices(table,pattern,kind):
    # group one known label per concept, keeping the phrase-internal order.
    words,owner,_=role_enum.instance(table,0,pattern,kind)
    labels={o:tuple(t for t,x in zip(words,owner,strict=True) if x==o) for o in set(owner)}
    for layout in permutations(sorted(labels)):
        items=[]
        expect={}
        for lang,f in layout:
            start=len(items)
            items.extend(labels[lang,f])
            if not f:
                expect[lang]=(start,len(items)-1)
        yield items,expect


def check_pair(words,expect,hits):
    # Keep ALL intervals except strict subsets of the true witnesses.
    # This includes windows that can reappear when a long superwindow breaks.
    spans=ordered.restrict(words,align.intervals(words),set(),"order")
    pool={"en":[], "ru":[]}
    for s in spans:
        left,right=expect[s.lang]
        if left<=s.start<=s.end<=right and (s.start,s.end)!=(left,right):
            continue
        pool[s.lang].append(s)
    winners=[]
    max_hits=-1
    for a,b in product(pool["en"],pool["ru"]):
        rank=align.candidate(a,b)
        if rank is None:
            continue
        if rank[0]>max_hits:
            max_hits=rank[0]
            winners=[]
        if rank[0]==max_hits:
            winners.append(((a.start,a.end),(b.start,b.end)))
    if winners!=[(expect["en"],expect["ru"])] or max_hits!=hits:
        raise AssertionError((words,expect,winners,max_hits))


def check():
    table=role_enum.labels()
    result=Counter()
    for kind,hits in (("normal",7),("partial",5),("conflict",6)):
        for pat in product(*(ordered.ORDERS[l] for l in ("ru","ru","en","en"))):
            for words,expect in choices(table,pat,kind):
                check_pair(words,expect,hits)
                result[kind]+=1
    return dict(unique_maximum=result)


if __name__=="__main__":
    from . import audit
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    out=check()
    print(out)
    audit.write(args.out,out)
