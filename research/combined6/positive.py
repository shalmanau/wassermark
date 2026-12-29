"""Rescore R5 checks, fresh entity checks and published one-shot chat outputs."""
from collections import Counter,defaultdict
import argparse
import json
from pathlib import Path
import numpy as np
from wassermark.combined import CombinedReader
from wassermark.prose_generate import vocabulary
from wassermark.joint_reader import JointKey, JointReader
from wassermark import entities as e
from research.combined.positive import list_cases, measurements, sentence_cases, SEEDS
from research.paired_entities.screen import KEYS, views

HERE=Path(__file__).parent
LEVELS=(.001,.01)


def stories(k,seed):
    num=int(np.random.default_rng([632130,seed]).integers(65536))
    for bits in (0,8,16):
        value=None if not bits else num%(1<<bits)
        events=e.select(k.entities,bits,value)
        for label,text in views(events):
            yield label,bits,value,text


def sources():
    for row in json.loads((HERE.parent/"ordinary_prose/answers.json").read_bytes()):
        b=None if row["arm"]=="plain" else row["bits"]
        yield row['key'],row["model"]+"_"+row["arm"],b,row["value"],row["text"]


def result(hit,bits,value):
    if bits is None:
        return "false" if hit.detected else "tn"
    return hit.reason if not hit.detected else (
        "correct" if (hit.bits,hit.value)==(bits,value) else "wrong")


def run(tok,out):
    v=vocabulary(tok)
    counts=defaultdict(Counter)
    skipped=Counter()
    for channel,seeds in (("order",SEEDS),("examples",range(631611,631635)),("editorial",SEEDS),
                          ("entities",KEYS),("ordinary",[3643,3671,3691])):
        for seed in seeds:
            k=JointKey.demo(seed)
            new=JointReader(v,k)
            if channel=="ordinary":
                items=[r[1:] for r in sources() if r[0]==seed]
            else:
                items=(measurements(seed,k,new) if channel=="examples" else
                       list_cases(k,new) if channel=="order" else
                       sentence_cases(k,new) if channel=="editorial" else stories(k,seed))
            for variant,bits,value,text in items:
                if text is None:
                    skipped[channel]+=1
                    continue
                prev=CombinedReader.evaluate(new,text)
                facts=e.extract(text)
                now=new.extend(prev,facts)
                comp=None
                if channel=="entities":
                    comp=new.entities.from_sets(facts,alpha=.01)
                for a in LEVELS:
                    c=counts[channel,variant,a]
                    hit=now.decide(a)
                    got=result(hit,bits,value)
                    c[got]+=1
                    c["n"]+=1
                    if channel=="entities":
                        before=(comp.detected and comp.p<=a and (comp.bits,comp.value)==(bits,value))
                    else:
                        before=result(prev.decide(a),bits,value)=="correct"
                    c["before"]+=before
                    c["lost"]+=before and got!="correct"
                    c["eligible"]+=now.costs.entities!=0
                    c["active"]+="entities" in hit.channels
            print(channel,seed,"checked",flush=True)
    records=dict(rows=[dict(channel=c,variant=v,alpha=a,**dict(x))
                     for (c,v,a),x in counts.items()],unavailable=skipped)
    out.write_text(json.dumps(records,indent=2)+"\n")
    for a in LEVELS:
        for name in ("order","examples","editorial","entities","ordinary"):
            print(a,name,sum((c for (channel,mode,b),c in counts.items()
                   if channel==name and b==a),Counter()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tok",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
