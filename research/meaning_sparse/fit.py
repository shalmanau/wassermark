"""Simulate selection under a token budget, learning with no payloads or test labels."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import math
import sys
from .probe import run


class Names(set):
    numerals=False


def train(w,limit,n):
    freq=Counter(json.loads((w/'sparse_data/freq.json').read_text()))
    examples=json.loads((w/'sparse_data/diff.json').read_text())
    # Extract the first n articles, including documents with zero edits.
    examples=examples[:n]
    total=freq.total()
    budget=limit*total
    remaining=[set(forms) for _,_,forms in examples]
    chosen=[]
    used=0
    while remaining:
        counts=Counter(x for forms in remaining for x in forms)
        active=[(amount/(freq[x]+60)**.61,x) for x,amount in counts.items()
                if amount>=2 and not x.isdecimal() and len(x)<=28 and used+freq[x]<=budget]
        if not active:break
        _,best=max(active)
        chosen.append(best)
        used+=freq[best]
        remaining=[s for s in remaining if best not in s]
    return dict(n=len(examples),covered=len(examples)-len(remaining),words=chosen,
                mass=used/total,limit=limit)


def main(w,folder):
    first=json.loads((w/'sparse_data/checkpoints.json').read_text())['50']
    rows={}
    views={'B':False,'A':False}
    for size,until in ((50,first),(150,None)):
        for mass in (5,10,15):
            key=str(size)+'-'+str(mass)
            fit=train(w,mass*.01,until)
            views[key]=Names(fit['words'])
            views[key+'n']=set(fit['words'])
            rows[key]=fit
            print(key,len(fit['words']),round(fit['mass'],3),fit['covered'],fit['n'],flush=True)
    (folder/'masks.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    run(w,folder/'trained.json',custom=views,path='primary_p5')


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
