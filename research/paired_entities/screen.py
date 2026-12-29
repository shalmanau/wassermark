"""Small structured screen before any model is asked to realize a story."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import chain,combinations
import json
from pathlib import Path
import time
import numpy as np
from wassermark import entities as e

HERE=Path(__file__).parent
KEYS=range(632101,632125)
LEVELS=(.001,.01)


def check_latin():
    k=e.key(632100)
    reader=e.Reader(k,method="Latin")
    for slot in range(e.L):
        rows=e.select(k,*e.payload(slot),method="Latin")
        facts=tuple(map(frozenset,zip(*rows,strict=True)))
        hit=reader.from_sets(facts)
        assert hit.detected and e.slot(hit.bits,hit.value)==slot and hit.matched==6
        internal=tuple(tuple(r.index(y) for r,y in zip(k.permutations,row,strict=True)) for row in rows)
        assert (e.latin_rank(internal)*k.a+k.b)%e.P==slot
    print("Latin slots",e.L,flush=True)
    return e.L


def views(events):
    src=e.story(events)
    flat=list(chain(*e.terms(events)))
    ids=list(chain(*events))
    assert all(src.lower().split().count(u.lower())<=1 for u in flat)
    import re
    def change(drop,alts):
        edits={flat[i]:v for i,v in zip(drop,alts,strict=True)}
        pattern=r"\b(?:"+"|".join(re.escape(v) for v in edits)+r")\b"
        s,n=re.subn(pattern,lambda m:edits[m.group(0)],src)
        assert n==len(edits)
        return s
    def drop(items):
        return change(items,[""]*len(items))
    yield "base",src
    yield "ru",e.story(events,"ru")
    for i in range(6):
        j=(ids[i]+1)%e.Q
        while j in ids[i%3::3]:
            j=(j+1)%e.Q
        other=e.vocabulary()[i%3][j]["en"]
        yield "delete",drop([i])
        yield "replace",change([i],[other])
        yield "insert",change([i],[flat[i]+" "+other])
        yield "unknown",change([i],[("someone","somewhere","something")[i%3]])
    for pair in combinations(range(6),2):
        yield "double",drop(pair)
    yield "lost_event",drop([0,1,2])
    yield "lost_event",drop([3,4,5])
    yield "wrong_owner",change([2,5],[flat[5],flat[2]])


def outcome(hit,bits,val,a):
    if not hit.detected or hit.p>a:
        return "refusal"
    if (hit.bits,hit.value)!=(bits,val):
        return "wrong"
    return "correct"


def run():
    data=dict(table_sha256=sha256(Path(e.__file__).with_suffix('.json').read_bytes()).hexdigest(),
              latin_slots=check_latin(),methods={})
    for method in e.MODES:
        stats={str(a):defaultdict(Counter) for a in LEVELS}
        ms=[]
        setup=[]
        counts=Counter()
        for seed in KEYS:
            k=e.key(seed)
            t=time.process_time_ns()
            reader=e.Reader(k,method=method)
            setup.append((time.process_time_ns()-t)/1e6)
            num=int(np.random.default_rng([632130,seed]).integers(65536))
            for bits in (0,8,16):
                value=None if not bits else num%(1<<bits)
                events=e.select(k,bits,value,method=method)
                for name,text in views(events):
                    t=time.process_time_ns()
                    hit=reader.detect(text,alpha=.01)
                    ms.append((time.process_time_ns()-t)/1e6)
                    counts[name]+=1
                    for a in LEVELS:
                        status=outcome(hit,bits,value,a)
                        stats[str(a)][name][status]+=1
        s=stats["0.001"]
        ok=lambda n:s[n]["correct"]
        gate=(ok("base")==ok("ru")==72 and
              all(ok(m)>=counts[m]*.95 for m in ("delete","replace","insert","unknown")) and
              all(row["wrong"]==0 for row in s.values()))
        data["methods"][method]=dict(levels=stats,n=counts,times_ms=np.percentile(ms,[50,95]).tolist(),
                   setup_ms=np.percentile(setup,[50,95]).tolist(),gate=gate)
        print(method,gate,"p50 p95",np.percentile(ms,[50,95]).round(3),
              [(name,ok(name),v["wrong"]) for name,v in s.items()],flush=True)
    return data


if __name__=="__main__":
    data=run()
    (HERE/"screen.json").write_text(json.dumps(data,indent=2)+"\n")
