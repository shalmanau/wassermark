"""S23b and c. Evaluate the locked message samples without language-model calls."""
from collections import Counter
import json
from itertools import combinations
from functools import partial
from pathlib import Path
import time
import numpy as np
from wassermark.event_code import EventKey,EventCode,radius,plan,Q,rs
from research.aligned_entities.blocks_verify import overlap, INITIAL, BLOCKS

HERE=Path(__file__).parent
KEYS=(632871,632873,632879)
KEYSC=(632891,632893,632897)


def check(c,rows,n,data,times,counts,key):
    t=time.process_time_ns()
    hit=c.read(rows)
    times.append((time.process_time_ns()-t)/1.e6)
    if hit.detected and hit.data==data and hit.size==n:
        counts[key]+=1
    else:
        raise AssertionError((key,rows,n,data,hit))


def pack(values):
    return [tuple(values[i:i+3]) for i in range(0,len(values),3)]


def visible(rows,keep):
    seen=set(keep)
    return pack(tuple(x if j in seen else None for j,x in enumerate(sum(rows,()))))


def base_trial(n,seed):
    key=EventKey.demo(seed)
    gen=np.random.default_rng([632883,n,seed])
    b=EventCode(key,version='b')
    fixed=EventCode(key,version='b',fixed=n)
    counts=Counter()
    times=[]
    hold=partial(check,b)
    random=[gen.bytes(j) for j in range(1,n+1)]
    messages=[None,bytes(n),b'\xff'*n,*random]
    if n==8:
        messages.append("парк".encode())
    k=max(4,rs.DIM[n])
    for body in messages:
        rows=b.encode(body,n=n)
        hold(rows,n,body,times,counts,"original")
        for j in range(3*n):
            case=visible(rows,[i for i in range(3*n) if i!=j])
            gen.shuffle(case)
            hold(case,n,body,times,counts,"one_cell")
        for number in range(1,n-k//3+1):
            if 3*(n-number)<k:
                continue
            for lost in combinations(range(n),number):
                case=[r for i,r in enumerate(rows) if i not in lost]
                gen.shuffle(case)
                hold(case,n,body,times,counts,"rows")
    from math import comb
    if comb(3*n,k)<=5000:
        patterns=combinations(range(n*3),k)
    else:
        patterns=(gen.choice(n*3,k,replace=False) for _ in range(5000))
    data=random[-1]
    origin=b.encode(data,n=n)
    for idx in patterns:
        rows=visible(origin,idx)
        gen.shuffle(rows)
        hold(rows,n,data,times,counts,"minimal")
        hit=fixed.read(rows)
        assert hit.detected and hit.data==data
        counts["minimal_fixed"]+=1
        counts["minimal_uncorrected"]+=0
        counts["unadjusted_more_optimistic"]+=int(hit.p<plan(sum(any(x is not None for x in r) for r in rows),k,'b')[1])
    return dict(n=n,seed=seed,counts=dict(counts),ms=np.percentile(times,[50,95,99]).tolist())


def strong_trial(n,seed):
    key=EventKey.demo(seed)
    b=EventCode(key,version='b')
    c=EventCode(key,version='c')
    counts=Counter()
    times=[]
    groups=[]
    for data in (None,bytes(n),b'\xff'*n):
        check(c,c.encode(data,n=n),n,data,times,counts,'endpoints')
    for s in range(max(4,rs.DIM[n]),3*n+1):
        gen=np.random.default_rng([632899,seed,n,s])
        budget=radius(n,s,'c')
        group=Counter()
        for i in range(50):
            w=int(gen.integers(n+1))
            msg=gen.bytes(w) if w else None
            places=gen.permutation(n*3)
            # Same position, same edit mechanism in each version's own coordinates.
            edits=[(int(j),int(gen.integers(1,Q))) for j in places[:budget]]
            shuffle=gen.permutation(n)
            for title,reader in (('c',c),('b',b)):
                source=sum(reader.encode(msg,n=n),())
                vals=list(source)
                for j in places[s:]:
                    vals[j]=None
                for jj,(j,offset) in enumerate(edits):
                    vals[j]=source[(j+3)%(3*n)] if i%2==1 and jj==0 else (source[j]+offset)%Q
                    assert vals[j]!=source[j]
                rows=pack(vals)
                rows=[rows[t] for t in shuffle]
                if title=='c':
                    check(c,rows,n,msg,times,counts,'mixed')
                    group['correct']+=1
                else:
                    z=b.read(rows)
                    status='b_refusal' if not z.detected else 'b_correct' if z.data==msg and z.size==n else 'b_wrong'
                    group[status]+=1
                    counts[status]+=1
            counts['with_error' if budget else 'only_losses']+=1
        groups.append(dict(s=s,e=budget,**dict(group)))
    return dict(n=n,seed=seed,counts=dict(counts),groups=groups,
                ms=np.percentile(times,[50,95,99]).tolist())


def finite():
    result={}
    for version,matrix in [('b',INITIAL),('c',BLOCKS)]:
        maxprice=max((plan(r,s,version)[1],r,s) for r in range(1,9) for s in range(r,3*r+1))
        assert maxprice[0]<.001
        gaps=[]
        for n,m in combinations(range(2,9),2):
            cap=overlap(n,m,matrix)
            for r in range(1,n+1):
                for s in range(r,3*r+1):
                    e,f=radius(n,s,version),radius(m,s,version)
                    if min(e,f)>=0:
                        gap=s-e-f-cap[r]
                        assert gap>0
                        gaps.append(gap)
        result[version]=dict(maxprice=list(maxprice),smallest_gap=min(gaps))
    return result


def main():
    report=dict(check=finite(),b=[],c=[])
    for version,fn,seeds in [('c',strong_trial,KEYSC),('b',base_trial,KEYS)]:
        for n in range(2,9):
            for seed in seeds:
                entry=fn(n,seed)
                report[version].append(entry)
                print(version,n,seed,entry['counts'],entry['ms'][:2],flush=True)
        (HERE/('auto_'+version+'.json')).write_text(json.dumps({version:report[version],
                   'audit':report['check'][version]},indent=2)+"\n")


if __name__=="__main__":
    main()
