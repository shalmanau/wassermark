"""Fixed-key diversity, one-token changes and all directed ambiguity switches."""
from __future__ import annotations

from collections import Counter
from itertools import product, permutations, combinations
from math import comb
from statistics import median
import time

import numpy as np

from wassermark import grammar_verb as gv

from .pilot import HERE, LANG, fixed_file
from .verb_pilot import package,data,writer


def repeated():
    results=[]
    for mode,fresh,seed,m in product(("diverse","transfer"),(False,True),
                                    (889601,889603,889607),(None,b"\x00",b"\x00\x00")):
        out=Counter()
        key=gv.Key.demo(seed)
        size=8*len(m or b"")
        for i in range(128):
            rng=np.random.default_rng([889609,seed,size,i])
            trial=gv.Key.demo([889613,seed,size,i]) if fresh else key
            reader=gv.Exercise(trial,mode=mode)
            row=gv.best(reader.proposals(m,rng=rng))
            if row:
                y=reader.detect(gv.render(row))
                assert y.detected and y.data==m
            out[row[:-1] if row else None]+=1
        fail=out.pop(None,0)
        pairs=comb(out.total(),2)
        same=sum(comb(c,2) for c in out.values())
        results.append(dict(mode=mode,fresh=fresh,seed=seed,bits=size,unique=len(out),failed=fail,
                            same=same,pairs=pairs,collision=same/pairs if pairs else None))
    return results


def actions(ids,lang):
    return [v[lang] for v in gv.ge.concepts(ids[:-1])]+[gv.ACTIONS[ids[-1]][0 if lang=="en" else 1]]


def edits(rows):
    results={}
    for mode in ("transfer","diverse"):
        counts=Counter()
        shifts=Counter()
        for r in rows:
            i=r["id"]
            target=data(i)
            sender=gv.Exercise(writer(i).key,mode=mode)
            options=sender.proposals(target,rng=np.random.default_rng([907019,i]))
            ids=gv.best(options)
            if ids is None:
                counts["no_example"]+=1
                continue
            for lang in LANG:
                text=gv.render(ids,lang)
                assert [*gv.extract(text)]==[{z} for z in ids]
                tokens=gv.ge._WORD.findall(text)
                new=actions([(x+1)%q for x,q in zip(ids,gv.CAPACITY,strict=True)],lang)
                spare="elsewhere" if lang=="en" else "снова"
                assert not any(gv.extract(spare))
                def trial(label,words,alpha=.001):
                    sentence=" ".join(words)
                    y=sender.detect(sentence,alpha=alpha)
                    assert y.detected and y.data==target
                    counts[label]+=1
                    return sentence
                indices={}
                for j,t in enumerate(tokens):
                    for role,s in enumerate(gv.extract(t)):
                        if s:
                            assert role not in indices
                            indices[role]=j
                assert len(indices)==7
                for j in range(len(tokens)+1):
                    if j<len(tokens):
                        trial("delete",tokens[:j]+tokens[j+1:])
                    for word in actions(ids,lang)+new+[spare]:
                        trial("insert",tokens[:j]+[word]+tokens[j:])
                        if j<len(tokens) and word.casefold()!=tokens[j].casefold():
                            trial("replace",tokens[:j]+[word]+tokens[j+1:])
                for a,b in permutations(range(7),2):
                    sentence=tokens.copy()
                    sentence[indices[a]]=new[b]
                    obs=gv.extract(" ".join(sentence))
                    assert not obs[a] and len(obs[b])==2
                    shifts[f"{a}>{b}"]+=1
                for a,b in combinations(range(7),2):
                    sentence=[t for j,t in enumerate(tokens) if j not in {indices[a],indices[b]}]
                    text=trial("two_deleted",sentence,.01)
                    counts["two_primary"]+=sender.detect(text).detected
        assert len(shifts)==42 and len(set(shifts.values()))==1
        results[mode]=dict(actions=dict(counts),cross_role=dict(sorted(shifts.items())))
    return results


def timing(rows):
    for mode in ("transfer","diverse"):
        durations={"read":[],"generate":[]}
        for r in rows:
            i=r["id"]
            target=data(i)
            sender=gv.Exercise(writer(i).key,mode=mode)
            rng=np.random.default_rng([907033,i])
            for lang in LANG:
                text=sender.generate(target,lang=lang,rng=rng)
                if text is None:
                    continue
                a,b=[],[]
                for j in range(22):
                    t=time.process_time_ns()
                    sender.detect(text)
                    u=time.process_time_ns()
                    sender.generate(target,lang=lang,rng=rng)
                    v=time.process_time_ns()
                    if j:
                        a.append((u-t)*1.e-6)
                        b.append((v-u)*1.e-6)
                durations["read"].append(median(a))
                durations["generate"].append(median(b))
        print(mode,{k:dict(n=len(v),ms=median(v),p95_ms=float(np.percentile(v,95)))
                    for k,v in durations.items()})


if __name__=="__main__":
    rows=package()
    report=dict(repeated=repeated(),edits=edits(rows))
    relevant=[r for r in report["repeated"]
              if not r["fresh"] and r["bits"]==16 and r["mode"]=="diverse"]
    report["diversity_pass"]=all(
        r["unique"]>=12 and r["collision"] is not None and r["collision"]<.15
        for r in relevant)
    fixed_file(HERE/"verb_checks.json",report)
    for result in relevant:
        print(result)
    print(report["diversity_pass"])
    for mode,d in report["edits"].items():
        print(mode,d["actions"],d["cross_role"]["0>1"])
    timing(rows)
