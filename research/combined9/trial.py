"""Reproduce the R9 eligibility checks, fixed-key negatives and literal edits."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import binomtest

from wassermark import cities as c,event_extra
from wassermark.daylight_reader import DaylightKey,DaylightReader,cues,daylight,words
from wassermark.event_reader import UniversalKey,UniversalReader
from wassermark.prose_generate import vocabulary

KEYS=(634301,634303,634307)
LEVELS=(.001,.01)


def check():
    ids=[0,1,48,49]
    inventory={}
    for lang in c.LANGS:
        t=c.render(ids,lang)
        assert c.extract(t)==frozenset(ids)
        plain=words(t)&cues()
        assert len(plain)>=3 and not cues().intersection(c.vocabulary()[1])
        inventory[lang]=sorted(plain)
    rows=tuple((j,j,j) for j in range(event_extra.Q))+((None,None,None),)
    for lang in ("ru","en"):
        assert not words(event_extra.render(rows,lang)) & cues()
        assert not set(event_extra.aliases()) & cues()
    return dict(cues=sorted(cues()),source=inventory)


def negative_corpus(mode,shape,count):
    rng=np.random.default_rng([634313,mode,shape])
    start=c.OFFSETS[mode]
    n,s,*_=c.TABLES[mode]
    names=c.vocabulary()[0]
    for i in range(count):
        ids=[start+x for x in rng.choice(n,shape,replace=False).tolist()]+[
            start+n+x for x in rng.choice(s,4-shape,replace=False).tolist()]
        text="Daylight depends on the season and latitude. Compare June and December in "
        yield text+" and ".join(names[j]["names"][0] for j in ids)+"."


def negative(out):
    data=[]
    for mode in range(3):
        for shape,n in ((1,12000),(2,6000)):
            price=c.price(mode,shape,4-shape)
            docs=list(negative_corpus(mode,shape,n))
            for seed in KEYS:
                r=DaylightReader(None,DaylightKey.demo(seed))
                k=0
                for text in docs:
                    scores=r.evaluate(text)
                    a,b=[scores.decide(level) for level in LEVELS]
                    assert a==b and scores.costs.daylight==price
                    k+=a.detected
                test=binomtest(k,n,price)
                entry=dict(mode=mode,shape=shape,seed=seed,n=n,fp=k,price=price,
                           ci=list(test.proportion_ci()),adjusted=min(1.,18*test.pvalue))
                print(seed,mode,shape,k,price,round(entry["adjusted"],7),flush=True)
                data.append(entry)
                out.write_text(json.dumps(data,indent=2)+"\n")


def edits(text,lang,i,target,other):
    name={"en":"Emma","de":"Emma","ru":"Анна"}[lang]
    word={"en":"daylight","de":"Juni","ru":"июне"}[lang]
    yield "original",text
    start,stop=target.span()
    yield "sub",text[:start]+other+text[stop:]
    yield "del",text[:start]+text[stop:]
    yield "cue",text[:start]+word+" "+text[start:]
    yield "clash",text[:start]+name+" "+text[start:]


def cases(reader,seed,family,bits):
    rng=np.random.default_rng([634311,seed,bits])
    geo=family=="daylight"
    vocab=event_extra.vocabulary()
    for i in range(20):
        data=rng.bytes(bits//8) if bits else None
        value=int.from_bytes(data,"big") if bits else None
        for lang in c.LANGS if geo else ("ru","en"):
            if geo:
                text=reader.cities.write(bits,value,lang=lang)
                lookup=c.vocabulary()[1]
                matches=[m for m in c.TOKENS.finditer(text) if c.normalize(m[0]) in lookup]
                assert len(matches)==4
                target=matches[i%len(matches)]
                first=c.OFFSETS[bits//8]
                pos=lookup[c.normalize(target[0])]
                j=first+(pos-first+1)%sum(c.TABLES[bits//8][:2])
                alt=c.vocabulary()[0][j]["names"][c.LANGS.index(lang)]
            else:
                text=reader.events.write(data,lang=lang)
                lookup=event_extra.aliases()
                matches=[m for m in c.TOKENS.finditer(text) if c.normalize(m[0]) in lookup]
                target=matches[i%len(matches)]
                role,pos=lookup[c.normalize(target[0])]
                alt=vocab[role][(pos+1)%event_extra.Q]["en" if lang=="en" else "form"]
            for attack,edited in edits(text,lang,i,target,alt):
                yield value,lang,attack,edited


def positive(out):
    result=dict(lexicon=check(),groups=[])
    for seed in KEYS:
        reader=DaylightReader(None,DaylightKey.demo(seed))
        reader.detect(reader.cities.write(16,123))
        for family in ("events","daylight"):
            times=[]
            counts=Counter()
            failures=[]
            for bits in range(0,65 if family=="events" else 17,8):
                for value,lang,attack,text in cases(reader,seed,family,bits):
                    tic=time.process_time_ns()
                    s=reader.evaluate(text)
                    a,b=[s.decide(level) for level in LEVELS]
                    times.append((time.process_time_ns()-tic)/1.e6)
                    ok=a==b and (a.detected,a.bits,a.value,a.channels)==(True,bits,value,(family,))
                    counts[attack+("_correct" if ok else "_error")]+=1
                    if not ok and len(failures)<4:
                        failures.append([bits,value,lang,attack,text,a,b])
            ms=np.percentile(times,[50,95,99]).tolist()
            print(seed,family,counts,ms,flush=True)
            result["groups"].append(dict(seed=seed,family=family,counts=dict(counts),ms=ms,failures=failures))
            out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")


def legacy(out,folder,tok):
    from research.combined.negative import groups,KEYS as old
    delta=[]
    summary={}
    readers={}
    for group,docs in groups(folder):
        visits=0
        for i,(text,_) in enumerate(docs):
            if daylight(text) is None:
                continue
            visits+=1
            if not readers:
                t=vocabulary(tok)
                readers={k:(UniversalReader(t,UniversalKey.demo(k)),DaylightReader(t,DaylightKey.demo(k))) for k in old}
            for k,(before,after) in readers.items():
                a=before.evaluate(text)
                b=after.evaluate(text)
                for alpha in LEVELS:
                    x,y=a.decide(alpha),b.decide(alpha)
                    if (x.detected,x.bits,x.value)!=(y.detected,y.bits,y.value):
                        delta.append(dict(group=group,i=i,key=k,level=alpha,before=x,after=y))
        summary[group]=dict(docs=len(docs),reassigned=visits)
        print(group,visits,len(delta),flush=True)
        out.write_text(json.dumps(dict(summary=summary,changes=delta),indent=2)+"\n")


if __name__=="__main__":
    {"positive":positive,"negative":negative,"legacy":legacy}[sys.argv[1]](*map(Path,sys.argv[2:]))
