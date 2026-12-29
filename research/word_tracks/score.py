"""Recompute the S33-G fixed comparison without any model calls."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import binomtest

from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.local_race import LocalRace
from wassermark.local_certificate import LocalCertificate
from wassermark.prose_generate import vocabulary
from wassermark.word_heads import HeadReader
from wassermark.wordcode import words
from research.word_heads.trial import local_p,LEVELS
from .blind import ARMS,MODELS,permutation,raw,safe_write
from .screen import MODES
from .workload import HERE,KEYS,QUESTIONS


def readers(tok,seed):
    key=np.random.default_rng([8,seed]).bytes(32)
    race=TrackRace(tok,key)
    old=LocalRace(tok,key)
    return (dict(s32=HeadReader(old))|
            {f"{m}-{v}":TrackReader(race,mode=m,scale=v) for m,v in MODES}),LocalCertificate(old)


def edits(text):
    seq=words(text)
    if not seq:
        return {k:"" for k in ("retyped","delete","insert","replace","long")}
    j=len(seq)//2
    word="действительно" if seq[j]!="действительно" else "обычно"
    return dict(retyped="   ".join(seq).upper(),
                delete=" ".join(seq[:j]+seq[j+1:]),
                insert=" ".join(seq[:j]+[word]+seq[j:]),
                replace=" ".join(seq[:j]+[word]+seq[j+1:]),
                long=" ".join(seq[:j]+["высококвалифицированный"*12]+seq[j+1:]))


def read(reader,text,variants):
    reader.detect(text)
    t0=time.process_time_ns()
    y=reader.certify(text)
    t1=time.process_time_ns()
    p=reader.detect(text)
    t2=time.process_time_ns()
    v={k:reader.detect(t) for k,t in variants.items()}
    assert y.clean==p==v['retyped']
    assert v['delete']<=y.deletion and v['replace']<=y.substitution and v['long']<=y.substitution
    assert v['insert']<=y.insertion
    return dict(clean=p,worst=y.worst,substitution=y.substitution,deletion=y.deletion,insertion=y.insertion,
                n=y.units,score=y.score,audit_ms=(t1-t0)/1e6,read_ms=(t2-t1)/1e6,**v)


def b7(reader,text,variants):
    x=reader.race
    t=time.process_time_ns()
    if len(words(text))<2:
        return dict(clean=1.,worst=1.,audit_ms=0.,**{k:1. for k in variants})
    a=reader.bounds(text,k=6).summary()
    tt=time.process_time_ns()
    b=max(a["delete"],a["syntax"]["sub"][-1],a["syntax"]["ins"][-1])
    v={k:local_p(x,s) for k,s in variants.items()}
    assert v["retyped"]==local_p(x,text)
    assert v['delete']<=a['delete']+1e-14
    assert v['insert']<=a['syntax']['ins'][-1]+1e-14
    assert v['replace']<=a['syntax']['sub'][-1]+1e-14
    return dict(clean=v['retyped'],worst=b,audit_ms=(tt-t)/1e6,**v)


def compare(one,two):
    gain=sum(a and not b for a,b in zip(one,two,strict=True))
    loss=sum(b and not a for a,b in zip(one,two,strict=True))
    p=float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.
    return dict(gain=gain,loss=loss,p=p,adjusted=min(1.,2*p))


def stats(rows):
    x={}
    for m in MODELS:
        by={a:sorted((r for r in rows if r['model']==m and r['arm']==a),key=lambda r:r['source']) for a in ARMS}
        modes={}
        for arm,sub in by.items():
            n=len(sub)
            assert n==12
            elapsed=sum(r['seconds'] for r in sub)
            tokens=sum(r['tokens'] for r in sub)
            metrics=dict(n=n,quality=sum(r["grade"]=="11" for r in sub),
                         rubric=[sum(int(r["grade"][j]) for r in sub) for j in (0,1)],
                         seconds=elapsed,tokens=tokens,capped=sum(r["capped"] for r in sub),
                         sec_per100=100*elapsed/max(tokens,1),
                         sampling_per100=100*sum(r['sampler'] for r in sub)/max(tokens,1),
                         avg_words=np.mean([r["words"] for r in sub]),
                         raced=sum(r['raced'] for r in sub),aligned=sum(r['aligned'] for r in sub),
                         decisions=sum(r['decisions'] for r in sub),off_prefix=sum(r["off_prefix"] or 0 for r in sub))
            table={}
            for name in sub[0]["marks"]:
                col={}
                for a in LEVELS:
                    c={t:int(sum(r['marks'][name][t]<=a for r in sub)) for t in
                       ("clean","worst","delete","replace","insert","long")}
                    c['joint']=int(sum(r['grade']=="11" and r['marks'][name]['worst']<=a for r in sub))
                    c['joint_clean']=int(sum(r['grade']=="11" and r['marks'][name]['clean']<=a for r in sub))
                    c['worst_ci']=list(binomtest(c['worst'],n).proportion_ci())
                    col[str(a)]=c
                for key in ("audit_ms","read_ms"):
                    if key in sub[0]["marks"][name]:
                        col[key]=np.percentile([r['marks'][name][key] for r in sub],[50,95]).tolist()
                table[name]=col
            modes[arm]=dict(info=metrics,methods=table)
        def passlist(arm,test,strict):
            return [r["marks"][test]["worst"]<=.01 and (not strict or r["grade"]=="11") for r in by[arm]]
        for k,strict in (("primary",False),("joint",True)):
            modes[k]=compare(passlist("tracks","rim3-3",strict),passlist("local","s32",strict))
        t=modes['tracks']
        c=t['methods']['rim3-3']
        modes['gate']=(c['0.01']['worst']>=5 and c['0.001']['worst']>=2 and c['0.01']['joint']>=4
                       and t['info']['quality']>=modes['plain']['info']['quality']-2)
        x[m]=modes
    x["advantage"]=sum(x[m]["primary"]["gain"]-x[m]["primary"]["loss"] for m in MODELS)
    x["gate"]=all(x[m]['gate'] for m in MODELS) and x['advantage']>=3
    return x


def replay(models):
    model_path=models/"Qwen3-0.6B/tokenizer.json"
    tok=vocabulary(model_path)
    grades=json.loads((HERE/'ratings.json').read_bytes())
    mapping={(i,m,a):grade for i in range(len(QUESTIONS)) for (m,a),grade in
             zip(permutation(i),grades[str(i)],strict=True)}
    review={}
    out=[]
    for r in json.loads((HERE/'answers.json').read_bytes()):
        i,m,a=r["source"],r["model"],r["arm"]
        grade=mapping.pop((i,m,a))
        text=r["text"]
        vs=edits(text)
        key=r['key']
        assert key==KEYS[i%3]
        if key not in review:
            review[key]=readers(tok,key)
        profiles,old=review[key]
        picks=profiles if a=="tracks" else {k:p for k,p in profiles.items() if k=="s32" or k=="rim3-3" and a=="plain"}
        marks={k:read(p,text,vs) for k,p in picks.items()}
        if a=="tracks":
            assert marks["s32"]["worst"]==marks["first1-1"]["worst"]
        else:
            marks['b7']=b7(old,text,vs)
        out.append(dict({k:v for k,v in r.items() if k!='text'},sha=sha256(text.encode()).hexdigest(),
                        grade=grade,words=len(words(text)),marks=marks))
    assert not mapping
    s=stats(out)
    (HERE/"results.json").write_text(json.dumps(dict(summary=s,records=out),indent=2,allow_nan=False)+"\n")
    for m in MODELS:
        print(m,s[m]["primary"],s[m]["joint"],s[m]["gate"])
        for a,k in (("plain","rim3-3"),("local","s32"),("tracks","rim3-3")):
            t=s[m][a]["methods"][k]
            print(a,s[m][a]["info"]["quality"],[t[str(q)][u] for q in LEVELS for u in ("clean","worst","joint")])


def export(root,models):
    rows,run=raw(root,models)
    safe_write(HERE/"run.json",json.dumps(run,indent=2)+"\n")
    cleaned=[{k:v for k,v in r.items() if k!="ids"} for r in rows.values()]
    safe_write(HERE/"answers.json",json.dumps(cleaned,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    if len(sys.argv)==3:
        export(Path(sys.argv[2]),Path(sys.argv[1]))
    replay(Path(sys.argv[1]))
