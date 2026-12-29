"""Post-hoc sensitivity of S30d to one independent text grade. No rerating."""
import json
from math import comb
from pathlib import Path

import numpy as np

HERE=Path(__file__).parent
SOURCE=HERE.parent/"grammar_example"
ARMS=("base","full")
GROUPS=("methods","diffusion","coord")


def read(name):
    return json.loads((SOURCE/("structure_"+name+".json")).read_text())


def index(examples,ratings):
    # Rebuild packet assignment independently of the scoring module.
    order=np.random.default_rng(919043).permutation(48)
    labels,packets={},{}
    for k,g in enumerate(GROUPS):
        raw={}
        for idx in order[16*k:16*(k+1)]:
            j=int(idx)
            packets[j]=k
            r=examples[j]
            if r["issued"]:
                for arm in ARMS:
                    for lang in ("en","ru"):
                        raw.setdefault(r[arm][lang],[]).append((j,lang,arm))
        perm=np.random.default_rng([919049,k]).permutation(len(raw))
        assert len(raw)==len(ratings[g])
        for r,t in enumerate(perm):
            grade=ratings[g][r]
            assert grade["id"]==r
            for key in list(raw.values())[t]:
                assert key not in labels
                labels[key]=((k,r),grade["grade"])
    assert len(labels)==184 and len(set(v[0] for v in labels.values()))==166
    return labels,packets


def sign_exact(g,l):
    den=1<<(g+l)
    pr=2*sum(comb(g+l,i) for i in range(min(g,l)+1))/den
    return min(1.,pr)


def compare(obs,flip=None):
    rows=[]
    for r in obs:
        a,c=[int(r[arm]["q"] ^ (r[arm]["slot"]==flip)) for arm in ARMS]
        b,d=[int(r[arm]["read"]) for arm in ARMS]
        rows.append((a,c,b,d,a*b,c*d))
    groups={}
    for i,tag in enumerate(("quality","read","joint")):
        x,y=2*i,2*i+1
        g=sum(r[y]>r[x] for r in rows)
        l=sum(r[y]<r[x] for r in rows)
        groups[tag]=dict(a=sum(r[x] for r in rows),c=sum(r[y] for r in rows),
                         gain=g,loss=l,delta=g-l)
    j=groups["joint"]
    d_a=sum((c-a)*(d+b) for a,c,b,d,_,_ in rows)/2
    d_b=sum((d-b)*(c+a) for a,c,b,d,_,_ in rows)/2
    assert j["delta"]==d_a+d_b
    j.update(read_part=d_b,quality_part=d_a)
    j["p_2"]=min(1.,2*sign_exact(j["gain"],j["loss"]))
    return groups


def point(row,g,labels):
    r=dict(group=g[row["id"]])
    for arm in ARMS:
        a=row[arm]
        if not row["issued"]:
            r[arm]=dict(slot=(-1,-1),q=False,read=False)
            continue
        slot,grade=labels[(row["id"],row["lang"],arm)]
        assert grade==a["grade"]
        r[arm]=dict(slot=slot,q=grade=="111",read=a["primary"]=="correct")
        assert a["joint"]==bool(r[arm]["q"] and r[arm]["read"])
    return r


def analyse():
    examples,ratings,scores=map(read,("examples","ratings","scores"))
    labels,g=index(examples,ratings)
    result={}
    for lang in ("en","ru"):
        sample=[point(r,g,labels) for r in scores["decisions"] if r["lang"]==lang]
        assert len(sample)==48
        orig=compare(sample)
        direction=lang+("-ru" if lang=="en" else "-en")
        prior=scores["languages"][direction]
        assert orig["joint"]["p_2"]==prior["paired"]["bonferroni"]
        groups=[compare([r for r in sample if r["group"]==i]) for i in range(3)]
        eligible={v[0] for k,v in labels.items() if k[1]==lang}
        flips=[compare(sample,j)["joint"] for j in sorted(eligible)]
        stats={k:[min(r[k] for r in flips),max(r[k] for r in flips)] for k in ("delta","p_2")}
        stats.update(checked=len(flips),significance_flips=sum(
            (v["p_2"]<.05)!=(orig["joint"]["p_2"]<.05) for v in flips))
        result[direction]=dict(original=orig,groups=groups,sensitivity=stats)
        print(direction,orig,stats,[r["joint"]["delta"] for r in groups])
    (HERE/"grammar.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    analyse()
