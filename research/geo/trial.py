"""S29 stress tests on all widths and paired comparisons against a random codebook."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import sys
import time
import numpy as np
from wassermark import cities as c
from research.geo_review.count import charges

KEYS=(634001,634003,634007)


def verify():
    first=c.CityReader(c.CityKey.demo(KEYS[0]))
    rows=[]
    for mode,(n,s,m,p) in enumerate(c.TABLES):
        possible=charges(n,s)
        risk={f"{a},{b}":c.price(mode,a,b) for a,b in possible}
        assert all(m*float(value)<=risk[f"{a},{b}"]<=.001 for (a,b),value in possible.items())
        pairs=set()
        for value in range(m):
            msg=value if mode else None
            places=first.encode(8*mode,msg)
            hit=first.read(places)
            assert hit.detected and (hit.bits,hit.value)==(mode*8,msg)
            for x,y in combinations(sorted(places),2):
                k=x*c.COUNT+y
                assert k not in pairs
                pairs.add(k)
                assert c.inverse_pair(mode,first.inverse[x],first.inverse[y])==value
        rows.append(dict(mode=mode,prices=risk,words=m,pairs=len(pairs),max_price=max(risk.values())))
    print("verified",[(r["words"],r["pairs"],r["max_price"]) for r in rows],flush=True)
    return rows


def corpus(seed,w):
    rng=np.random.default_rng([634013,seed,w])
    return ([None]*12 if not w else [0,*map(int,rng.integers(1,(1<<w)-1,size=10)),(1<<w)-1])


def classify(result,bits,value):
    if not result.detected:
        return "miss"
    return "correct" if (result.bits,result.value)==(bits,value) else "wrong"


def stress(seed,mode):
    w=mode*8
    reader=c.CityReader(c.CityKey.demo(seed))
    count=Counter()
    timings=[]
    failures=[]
    data=c.vocabulary()[0]
    for i,value in enumerate(corpus(seed,w)):
        places=reader.encode(w,value)
        if i in (0,1,2,11):
            for pos in range(4):
                intact=places[:pos]+places[pos+1:]
                count["erased_"+classify(reader.read(intact),w,value)]+=1
                for new in range(c.COUNT):
                    if new==places[pos]:
                        continue
                    count["changed_"+classify(reader.read((*intact,new)),w,value)]+=1
            for new in range(c.COUNT):
                if new not in places:
                    count["added_"+classify(reader.read((*places,new)),w,value)]+=1
        for j,lang in enumerate(c.LANGS):
            def check(text,label):
                tick=time.process_time_ns()
                hit=reader.detect(text)
                timings.append((time.process_time_ns()-tick)/1.e6)
                result=classify(hit,w,value)
                count[label+"_"+result]+=1
                if result!="correct" and len(failures)<4:
                    failures.append([label,value,text])
            original=reader.write(w,value,lang=lang)
            check(original,"original")
            check(" ".join(c.TOKENS.findall(original.upper())),"typed")
            other=["time","Zeit","час"][j]
            n=c.TABLES[mode][0]
            base=c.OFFSETS[mode]
            vals=[data[base+(places[0]-base+1)%n]["names"][j],
                  data[base+n+(places[2]-base-n+1)%c.TABLES[mode][1]]["names"][j],other]
            for token in c.TOKENS.finditer(original):
                l,r=original[:token.start()],original[token.end():]
                check(l+r,"del")
                for x in vals:
                    check(l+x+r,"sub")
                    check(l+x+" "+original[token.start():],"ins")
            for x in vals:
                check(original+" "+x,"ins")
    row=dict(seed=seed,width=w,counts=dict(count),failures=failures,ms=np.percentile(timings,[50,95,99]).tolist())
    print(seed,w,round(row['ms'][1],4),dict(count),flush=True)
    return row


def main(out):
    verify_data=verify()
    stream=[]
    for key in KEYS:
        for mode in range(3):
            stream.append(stress(key,mode))
            out.write_text(json.dumps(dict(verify=verify_data,records=stream),indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
