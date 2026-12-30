"""Public training counts trade editorial coverage for the cost of a token changing."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import math
import sys
from .probe import run,words
from .fit import Names


class Anchors(Names):
    anchor=True


def train(w):
    freq=Counter(json.loads((w/'sparse_data/freq.json').read_text()))
    corpus=json.loads((w/'sparse_data/diff.json').read_text())
    weights=Counter()
    corpus_origins=defaultdict(set)
    for doc,kind,pair in corpus:
        for x in pair:corpus_origins[x].add(doc)
    for doc,kind,pair in corpus:
        v=[x for x in pair if len(corpus_origins[x])>=2 and not x.isdecimal()]
        if v:
            # One cheap discriminant per transformation, no article-specific terms.
            best=min(v,key=lambda x:(freq[x]/(len(corpus_origins[x])+.2),x))
            weights[best]+=100.
    support=Counter()
    for a,b,n,m,high,q in json.loads((w/'spans.json').read_text()):
        if not high or min(n,m)<2:continue
        for x in sorted(set(words(a))^set(words(b))):
            if not x.isdecimal():support[x]+=high*q
    weights.update(support)
    seq=sorted(weights,key=lambda x:(-weights[x]/(freq[x]+60)**.61,x))
    return freq,seq


def get_masks(w):
    freq,seq=train(w)
    total=freq.total()
    for budget in (1,3,5,10,15):
        limit=budget*total/100
        use=0
        mask=[]
        for x in seq:
            if use+freq[x]>limit:break
            mask.append(x)
            use+=freq[x]
        yield str(budget),dict(limit=budget,words=mask,mass=round(use/total,6))


def main(w,folder):
    rows=dict(get_masks(w))
    views={'B':False,'A':False}
    for key,fit in rows.items():
        views[key]=Names(fit['words'])
        views[key+'a']=Anchors(fit['words'])
        print(key,len(fit['words']),fit['mass'],flush=True)
    (folder/'anchors.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    run(w,folder/'anchor_results.json',custom=views,path='primary_p5')


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
