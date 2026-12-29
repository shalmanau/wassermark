"""Prespecified screening before requesting new translations."""
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from wassermark import cities as c
from wassermark import geo_coordinates as g
from research.geo_editor.tasks import cases


def label(result,width,value,marked=True):
    if not result.detected:
        return "silent" if marked else "negative"
    if not marked:
        return "false"
    return "right" if (result.bits,result.value)==(width,value) else "wrong"


def trial(profile,base):
    points,buckets=g.grid(profile)
    h=Counter()
    for (x,y),(a,b) in zip(points,g.source(),strict=True):
        assert (x>0)==(a>0)
        step=g.GRID.get(profile,g.UNIT)
        assert 2*max(abs(a-x),abs(b-y))<=step
        d=next(i for i in range(9) if x%(g.UNIT//10**i)==0 and y%(g.UNIT//10**i)==0)
        h[d]+=1
    old=Counter()
    for r in base:
        if r["wide"]:
            continue
        reader=g.CoordinateReader(c.CityReader(c.CityKey.demo(r["key"])),profile)
        result=reader.detect(g.render(r["ids"],profile))
        old[label(result,r['bits'],r['num'],r["marked"])]+=1
    elapsed=[]
    metrics={}
    for seed in [631081,631083,631089]:
        author=c.CityReader(c.CityKey.demo(seed))
        reader=g.CoordinateReader(author,profile)
        for width in [0,8,16]:
            block=metrics.setdefault(width,Counter())
            gen=np.random.default_rng([631090,seed,width])
            for i in range(256):
                num=int(gen.integers(1<<width)) if width else None
                ids=author.encode(width,num)
                text=g.render(ids,profile)
                obs=tuple(points[j] for j in ids)
                assert g.extract(text)==obs
                t=time.perf_counter_ns()
                result=reader.detect(text)
                elapsed.append((time.perf_counter_ns()-t)/1e6)
                block["clean_"+label(result,width,num)]+=1
                block["exact_"+label(reader.read(obs,exact=True),width,num)]+=1
                j=i%4
                x,y=obs[j]
                drop=obs[:j]+obs[j+1:]
                swap=drop+((x,y+g.UNIT if y<179*g.UNIT else y-g.UNIT),)
                for op,sample in (("loss",drop),("step",swap)):
                    block[op+"_"+label(reader.read(sample),width,num)]+=1
    ok=(sum(v["clean_right"] for v in metrics.values())>=.98*2304 and old["right"]>=35 and
        old["wrong"]+sum(v["clean_wrong"] for v in metrics.values())==0 and np.percentile(elapsed,95)<10)
    return dict(cells=len(set(points)),max_bucket=max(map(len,(v for b in buckets for v in b.values()))),
                places_by_precision=h,prior=old,probes=metrics,median_ms=float(np.median(elapsed)),
                p95_ms=float(np.percentile(elapsed,95)),eligible=bool(ok))


if __name__=="__main__":
    base=cases()
    out={p:trial(p,base) for p in ("I","A","coarse","fine")}
    Path(__file__).with_name('cheap.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
