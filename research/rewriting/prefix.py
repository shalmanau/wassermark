"""Technical 20% initial-fragment experiment on all B5a/T1 rows."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import torch

from research.paired_prose.quality import Paired, LABELS
from research.rewriting.generate import docs, Paraphraser
from wassermark.wordcode import words
from wassermark.prose_token import ProseToken


def partition(s):
    spans=list(re.finditer(r"[а-яёa-z]+",s,re.I))
    n=len(spans)
    assert n==len(words(s))
    if not n:
        return "",s
    i=spans[(n-1)//5].end()
    return s[:i],s[i:]


def run(root,models,out,cache):
    torch.set_num_threads(1)
    data=list(docs(root,"en"))
    fragments=dict.fromkeys(partition(s)[0] for _,s in data)
    assert len(data)==192
    if cache.exists():
        existing=dict(map(json.loads,cache.read_text().splitlines()))
        if not existing.keys()<=fragments.keys():
            raise ValueError("unexpected source fragment")
        fragments.update(existing)
    todo=[s for s,p in fragments.items() if p is None]
    if todo:
        model=Paraphraser(models/"paws-t5","en")
        with cache.open("a") as out_cache:
            for i in range(0,len(todo),8):
                source=todo[i:i+8]
                out_text=model.transform(source)
                for s,t in zip(source,out_text,strict=True):
                    fragments[s]=t
                    out_cache.write(json.dumps([s,t])+"\n")
                out_cache.flush()
                if i%40==0:
                    print(len(todo),i+len(source),flush=True)
        del model
    tok=ProseToken(models.parent/"qwen/Qwen3-0.6B",method="unigram",seed=0).tok
    study=Paired(tok)
    records=[]
    for name,s in data:
        family,arm,_=name.split("-",2)
        a,b=partition(s)
        new=(fragments[a]+" "+b).strip() if a else s
        before,x=study.evaluate(s,arm)
        after,y=study.evaluate(new,arm)
        records.append(dict(family=family,arm=arm,changed=words(s)!=words(new),length=x!=y,
                         before=before,after=after))
    report=dict(count=len(records),unique=len(fragments),sha256=hashlib.sha256(cache.read_bytes()).hexdigest())
    for family in ("ar","fast"):
        block=report[family]={}
        for alpha in (.01,.001):
            stats=block[str(alpha)]={}
            for name,owner in LABELS.items():
                target=stats[name]={}
                for label in (owner,"plain"):
                    z=[r for r in records if r["family"]==family and r["arm"]==label]
                    assert len(z)==12
                    p=[r["before"][name]<=alpha for r in z]
                    q=[r["after"][name]<=alpha for r in z]
                    target[label]=dict(n=len(z),before=int(sum(p)),after=int(sum(q)),
                      retained=int(sum(x and y for x,y in zip(p,q,strict=True))),
                      changed=sum(r["changed"] for r in z),length=sum(r["length"] for r in z))
                if alpha==.01:
                    print(family,name,target[owner],flush=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","models","out","cache"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
