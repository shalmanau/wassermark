"""Reproduce the 2 * 65,537 round trips and public-list calculations."""

from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
import random
import resource
import sys
import time

from .channel import Book, LEVELS, evidence, payload
from .index import N, M


HERE=Path(__file__).parent
CLOCK=time.process_time


def oracle(scores,k,limit,protected):
    """Independent distributional DP including all ties."""
    n=len(scores)
    t=frozenset(sorted(range(n),key=lambda j:(-scores[j],j))[:k])
    weight=sum(scores[i] for i in t)
    h=1+k*(n-k) if protected else 0
    dist=[Counter({0:1})]+[Counter() for _ in range(k)]
    for x in scores:
        for i in range(k,0,-1):
            dist[i].update({a+x:b for a,b in dist[i-1].items()})
    assert sum(dist[k].values())==math.comb(n,k)
    if protected:
        dist[k][weight]-=1
        for a in t:
            for b in set(range(n))-t:
                dist[k][weight+scores[b]-scores[a]]-=1
    assert min(dist[k].values())>=0
    left=limit-h
    selected=Counter()
    for z,b in sorted(dist[k].items(),reverse=True):
        if b>left:
            break
        if b:
            selected[z]=b
        left-=b
    return t,selected


def direct(scores,k,limit,protected):
    """Small instance only."""
    t=frozenset(sorted(range(len(scores)),key=lambda i:(-scores[i],i))[:k])
    h=1+k*(len(scores)-k) if protected else 0
    groups={}
    for x in combinations(range(len(scores)),k):
        if protected and len(t.difference(x))<=1:
            continue
        groups.setdefault(sum(scores[i] for i in x),set()).add(frozenset(x))
    result=set()
    for _,plans in sorted(groups.items(),reverse=True):
        if h+len(result)+len(plans)>limit:
            break
        result.update(plans)
    return t,result


def small():
    n=8
    tests=0
    for k in (1,2,3,4):
        for scores in ([1]*n,range(n),[0,2,4,0,2,2,5,4]):
            for protected in (False,True):
                h=1+k*(n-k) if protected else 0
                for limit in range(h,math.comb(n,k)+1):
                    top,candidates,popped=evidence(scores,k,limit,protected)
                    assert (top,set(candidates))==direct(scores,k,limit,protected)
                    assert len(set(candidates))==len(candidates) and popped<=limit+1
                    tests+=1
    return tests


def neighborhood(book):
    hits=0
    for raw in (None,b"\0\0",b"\xff\xff",b"hu"):
        true=book.write(raw)
        assert book.read_top(true).raw==raw
        hits+=1
        for i in true:
            for j in set(range(N))-true:
                got=book.read_top((true-{i})|{j})
                assert got.raw==raw and got.plan==true
                hits+=1
    return hits


def measure(k):
    t=CLOCK()
    book=Book(72700+k,k)
    setup=CLOCK()-t
    hits=neighborhood(book)
    limit=LEVELS[k]*book.index.total//M
    h=1+k*(N-k)
    t=CLOCK()
    for i in range(M):
        raw=payload(i)
        x=book.write(raw)
        got=book.read_top(x)
        assert got is not None and got.raw==raw and got.plan==x
    roundtrip=CLOCK()-t
    rng=random.Random(72700+k)
    public_time=decode_time=write_time=0.
    extra,full,pops=[],[],[]
    status=Counter()
    for i in range(100):
        m=payload(rng.randrange(M))
        t=CLOCK()
        x=book.write(m)
        write_time+=CLOCK()-t
        scores=[rng.randrange(16) if i<50 else rng.randrange(-128,129) for _ in range(N)]
        if i%10==0:
            scores=[0]*N
        observations=[]
        for protected in (True,False):
            t=CLOCK()
            top,plans,popped=evidence(scores,k,limit,protected)
            public_time+=CLOCK()-t
            reference,levels=oracle(scores,k,limit,protected)
            assert top==reference and popped<=limit+1
            assert len(plans)==len(set(plans))
            assert Counter(sum(scores[j] for j in a) for a in plans)==levels
            assert not protected or all(len(top-p)>1 for p in plans)
            t=CLOCK()
            result=book.read(scores,protected=protected)
            decode_time+=CLOCK()-t
            assert result.extra_count==len(plans) and result.popped==popped
            assert result.price==Fraction(M*(len(plans)+(h if protected else 0)),book.index.total)
            assert result.price<=LEVELS[k]
            observations.append((len(plans),popped))
        extra.append(observations[0][0])
        full.append(observations[1][0])
        pops.append(observations[0][1])
        # Counterfactual rank example: one true member falls far below T.
        # The unprotected list may omit the true plan even with only one change.
        lost=min(x)
        outsider=min(set(range(N))-x)
        attacked=[1000 if j in x-{lost} else 900 if j==outsider else
                  -100 if j==lost else j for j in range(N)]
        guaranteed=book.read(attacked)
        assert guaranteed.result.raw==m and guaranteed.result.priority
        alt=book.read(attacked,protected=False)
        status["right" if alt.result and alt.result.raw==m else
               "wrong" if alt.result else "abstain"]+=1
    return dict(seed=72700+k,mod=book.index.q, table_bytes=book.index.nbytes,
                size=book.index.total,limit=limit,core=h,neighbor_tests=hits,
                all_messages=M,vectors=100,dp_checked=200,
                protected_extra=sum(extra),max_heap_pop=max(pops),
                unprotected_size=sum(full),unprotected_explicit_attack=dict(status),
                cpu_seconds=dict(setup=round(setup,5),all_roundtrips=round(roundtrip,4),
                    public_per_vector=round(public_time/200,7),
                    write_per_plan=round(write_time/100,7),
                    decode_per_vector=round(decode_time/200,7)),
                cumulative_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    data={"small":small()}
    for k in LEVELS:
        data[str(k)]=measure(k)
        print(k,data[str(k)],flush=True)
    file=HERE/"audit.json"
    if sys.argv[1:]==["--write"]:
        file.write_text(json.dumps(data,indent=2)+"\n")
    else:
        expected=json.loads(file.read_text())
        for summary in (data,expected):
            for k in LEVELS:
                for key in ("cpu_seconds","cumulative_rss_kib"):
                    del summary[str(k)][key]
        assert data==expected

