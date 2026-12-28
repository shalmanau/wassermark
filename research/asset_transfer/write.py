"""Compare complete text readout from a variable menu with two-choice controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from research.word_payload.pilot import CASES, SEEDS
from .capacity import make_reader, choices
from .data import material, fingerprint
from .encode import encode

DESIGN=(("pair","pair"),("all","random"),("all","affine"),("strict","affine"))


def check(r,text,block,b,v):
    for i,source in enumerate(block):
        modified=text.copy()
        modified[i]=source["held"]
        z=r.decode(" ".join(modified))
        if not z.detected or (z.bits,z.value)!=(b,v):
            raise ArithmeticError("whole-sentence repair failed")


def run(root,out,split,stage):
    if stage=="smoke" and split!="validation":
        raise ValueError("smoke only on validation")
    items=material(root,split)
    size=20
    blocks=[items[i:i+size] for i in range(0,len(items)-size+1,size)]
    if stage=="smoke":
        blocks=blocks[:2]
    report=dict(split=split,stage=stage,n=size,blocks=len(blocks),tail=len(items)%size,
                ids=fingerprint(items),results={})
    for name,algorithm in DESIGN:
        timings=[]
        stats=Counter()
        details=[]
        for index,block in enumerate(blocks):
            for seed in SEEDS:
                r=make_reader(seed)
                start=time.process_time_ns()
                opts=choices(block,r,name)
                found=encode(r,opts,CASES,seed,index,algorithm=algorithm)
                dt=(time.process_time_ns()-start)/1e6
                timings.append(dt)
                log=[]
                for b,v in CASES:
                    stats[f"tried{b}"]+=1
                    if (b,v) not in found:
                        continue
                    at,text=found[b,v]
                    stats[f"found{b}"]+=1
                    for lim in (1,16,128,1024):
                        stats[f"by{lim}-{b}"]+=int(at<=lim)
                    check(r,text,block,b,v)
                    stats["restored"]+=len(text)
                    stats["changed"]+=sum(x["all"][0]!=t for x,t in zip(block,text,strict=True))
                    log.append([b,v,at])
                details.append(dict(block=index,seed=seed,found=log))
        result=dict(stats=stats,mean_ms=float(np.mean(timings)),median_ms=float(np.median(timings)),
                    p95_ms=float(np.percentile(timings,95)),details=details)
        report["results"][f"{name}-{algorithm}"]=result
        print(name,algorithm,round(result["mean_ms"],1),
              [(stats[f"found{b}"],stats[f"tried{b}"]) for b in (0,8,16)],
              [stats[f"by{n}-16"] for n in (1,16,128,1024)],stats["restored"],flush=True)
    a=report["results"]["all-affine"]
    b=report["results"]["all-random"]
    x=a["stats"]["found16"]/a["stats"]["tried16"]
    y=b["stats"]["found16"]/b["stats"]["tried16"]
    report["gate"]=x>=.5 and a["mean_ms"]<2000 if stage=="smoke" else x>=.7 and x-y>=.15
    print(report["gate"],flush=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--stage",choices=("smoke","full"),default="smoke")
    p.add_argument("--split",choices=("validation","test"),default="validation")
    run(**vars(p.parse_args()))
