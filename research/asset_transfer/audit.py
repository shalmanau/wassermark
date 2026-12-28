"""Generate blinded comparisons locally and aggregate grades without republishing text."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from research.word_payload.pilot import CASES
from .capacity import choices, make_reader
from .data import material, fingerprint
from .encode import encode


def sample(block, selected, index):
    changed=[i for i,(r,s) in enumerate(zip(block,selected,strict=True)) if r["all"][0]!=s]
    return np.random.default_rng([74809,index]).permutation(changed)[:5].astype(int).tolist()


def pairs(root, result):
    items=material(root,"test")
    if result["split"]!="test" or result["stage"]!="full" or result["ids"]!=fingerprint(items):
        raise ValueError("the report does not match the test sources")
    n,seed=20,2027
    r=make_reader(seed)
    rows=[]
    for entry in result["results"]["all-affine"]["details"]:
        if entry["seed"]!=seed:
            continue
        index=entry["block"]
        block=items[n*index:n*(index+1)]
        label=next(((b,v) for b,v,_ in entry["found"] if b==16),None)
        if label is None:
            continue
        out=encode(r,choices(block,r,"all"),CASES,seed,index)
        if entry["found"]!=[[b,v,out[b,v][0]] for b,v in CASES if (b,v) in out]:
            raise ArithmeticError("writer results changed")
        text=out[label][1]
        for j in sample(block,text,index):
            row=block[j]
            rows.append((index,row["id"],label[1],row["all"][0],text[j],row["held"]))
    rng=np.random.default_rng(74813)
    rng.shuffle(rows)
    for index,key,v,source,s,h in rows:
        swap=int(rng.integers(2))
        yield [source,*([h,s] if swap else [s,h])],[index,key,v,swap]


def summarize(labels, ratings):
    rows=[]
    for rec,line in zip(labels,ratings,strict=True):
        b,idx,value,swap=rec
        grades=line.split()
        if len(grades)!=2 or not all(len(g)==2 and set(g)<=set('012') for g in grades):
            raise ValueError("two grades per line, each with two digits from 0 to 2")
        rows.append(dict(block=b,id=idx,value=value,selected=grades[swap],held=grades[1-swap]))
    def counts(name):
        scores=[r[name] for r in rows]
        return dict(n=len(scores),both=scores.count('22'),full=sum(g[0]=='2' for g in scores),
                    contradiction=sum(g[0]=='0' for g in scores),language=sum(g[1]=='2' for g in scores))
    s,h=counts('selected'),counts('held')
    return dict(blocks=len({r['block'] for r in rows}),selected=s,held=h,
                selected_only=sum(r["selected"]=='22' and r['held']!='22' for r in rows),
                held_only=sum(r["selected"]!='22' and r['held']=='22' for r in rows),
                gate=bool(s['n'] and s['both']>=.9*s['n'] and not s['contradiction']),scores=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('blind',type=Path)
    p.add_argument('--report',type=Path,default=Path(__file__).with_name('test.json'))
    p.add_argument('--ratings',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    packet,labels=zip(*pairs(args.root,json.loads(args.report.read_text())),strict=True)
    data=json.dumps(packet,ensure_ascii=False,indent=2).encode()
    if args.ratings is None:
        args.blind.write_bytes(data)
        print(len(packet),sha256(data).hexdigest())
        return
    if args.blind.read_bytes()!=data or args.out is None:
        raise ValueError("blind packet changed or output path missing")
    result=summarize(labels,args.ratings.read_text().splitlines())
    result["packet_sha256"]=sha256(data).hexdigest()
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='scores'})


if __name__=="__main__":
    main()
