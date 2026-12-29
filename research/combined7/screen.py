"""Cross-check literal strings seen by R7, including every two-sentence loss."""
from collections import Counter,defaultdict
import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import time
import numpy as np
from wassermark.joint_reader import JointKey, JointReader
from wassermark.relation_reader import RelationReader
from wassermark.relation_payload import structural_cost
from wassermark.prose_generate import vocabulary
from research.relation_payload.tasks import cases,PROMPTS,HERE as R
from research.combined6.positive import result
from research.combined.negative import groups,KEYS
from research.paired_entities.edits import HERE as E,cases as e_cases,INSTR

HERE=Path(__file__).parent
ALPHAS=(.001,.01)


def readlines(path):
    return {row['id']:row['text'] for row in map(json.loads,path.read_text().splitlines())}


def examples(tok,factory=RelationReader):
    ru=readlines(R/"mt_ru.jsonl")
    de=readlines(R/"mt_de.jsonl")
    outputs=readlines(R/"outputs.jsonl")
    readers={}
    for c in cases():
        i,n,seed,data=c['id'],c['animals'],c['seed'],c['data']
        if seed not in readers:
            readers[seed]=factory(tok,JointKey.demo(seed))
        r=readers[seed]
        r.detect(c['text'])
        for name,text in (("original",c['text']),("mt_ru",ru[i]),("mt_de",de[i])):
            yield r,n,name,data,text
        for j,label in enumerate(PROMPTS):
            yield r,n,"4b_"+label,data,outputs[i*len(PROMPTS)+j]
        sentences=re.split(r"(?<=[.!?])\s+",c["text"])
        for count in (1,2):
            for part in combinations(range(len(sentences)),count):
                edited=" ".join(v for i,v in enumerate(sentences) if i not in part)
                yield r,n,"minus"+str(count),data,edited
    for seed in (2039,2047,2053):
        reader=factory(tok,JointKey.demo(seed))
        for data in (None,b"x",b"AB",bytes(3),b"Quiz",b"hello",b"school",b"student",
                     "парк".encode(),b"\xff"*8):
            n=8 if not data or len(data)<=4 else 10
            yield reader,n,"widths",data,reader.game.encode(data,animals=n)


def run(tokenizer,out,factory=RelationReader):
    tok=vocabulary(tokenizer)
    seen=defaultdict(Counter)
    ms=defaultdict(list)
    for i,(r,n,name,data,text) in enumerate(examples(tok,factory),1):
        solo=r.game.decode(text,alpha=.001)
        bits,value=(8*len(data),int.from_bytes(data,"big")) if data else (0,None)
        t=time.process_time_ns()
        scores=r.evaluate(text)
        answers={a:scores.decide(a) for a in ALPHAS}
        ms[n].append((time.process_time_ns()-t)/1.e6)
        for a,g in answers.items():
            c=seen[n,name,a]
            prev=result(solo,bits,value)
            now=result(g,bits,value)
            c['n']+=1
            c["alone"]+=prev=="correct"
            c["alone_wrong"]+=prev=="wrong"
            c[now]+=1
            c['lost']+=prev=="correct" and now!="correct"
            c['new_wrong']+=prev!="wrong" and now=="wrong"
        if i%500==0:
            print("processed",i,flush=True)
    records=[dict(animals=n,kind=kind,alpha=a,**dict(vals))
             for (n,kind,a),vals in seen.items()]
    times={k:np.percentile(v,[50,95]).tolist() for k,v in ms.items()}
    for n in ms:
        print(n,times[n],[(r['kind'],r['alone'],r.get('correct',0),r['new_wrong'])
               for r in records if r["animals"]==n and r["alpha"]==.001])
    out.write_text(json.dumps(dict(metrics=records,times_ms=times),indent=2)+"\n")


def audit(folder,tok,out):
    tok=vocabulary(tok)
    counts=defaultdict(Counter)
    def check(group,keys,text):
        c=counts[group]
        c["documents"]+=1
        if not structural_cost(text):
            return
        c["positive_cost"]+=1
        for seed in keys:
            reader=RelationReader(tok,JointKey.demo(seed))
            b=JointReader.evaluate(reader,text)
            n=reader.evaluate(text)
            for a in ALPHAS:
                original=b.decide(a)
                new=n.decide(a)
                if (original.detected,original.bits,original.value)!=(new.detected,new.bits,new.value):
                    c[f"different_{a}"]+=1
    for group,docs in groups(folder):
        for text,_ in docs:
            check(group,KEYS,text)
        print(group,counts[group],flush=True)
    origins=e_cases()
    for i,text in readlines(E/"outputs.jsonl").items():
        check("entities_E",[origins[i//len(INSTR)]["seed"]],text)
    for row in json.loads((HERE.parent/"ordinary_prose/answers.json").read_bytes()):
        check("R4",[row["key"]],row["text"])
    from research.combined.positive import list_cases,sentence_cases,measurements,SEEDS
    from research.combined6.positive import stories,KEYS as STORY
    for group,seeds in (("order",SEEDS),("examples",range(631611,631635)),("editorial",SEEDS),("story",STORY)):
        for seed in seeds:
            k=JointKey.demo(seed)
            r=JointReader(tok,k)
            items=(measurements(seed,k,r) if group=="examples" else
                   list_cases(k,r) if group=="order" else
                   sentence_cases(k,r) if group=="editorial" else stories(k,seed))
            for _,_,_,text in items:
                if text is not None:
                    check(group,[seed],text)
        print(group,counts[group],flush=True)
    out.write_text(json.dumps(dict(counts),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tok",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--audit",type=Path)
    a=p.parse_args()
    if a.audit:
        audit(a.audit,a.tok,a.out)
    else:
        run(a.tok,a.out)
