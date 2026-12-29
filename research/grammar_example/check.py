"""Small-alphabet exhaustive tests, repeated messages and visible-word edits."""
from collections import Counter
from itertools import combinations, product
import json
from math import comb,isqrt,prod
from pathlib import Path
import re

import numpy as np

from wassermark import grammar_example as ge
from .pilot import HERE, specification, writer


def alphabet():
    def prime(p):
        return p>=2 and all(p%d for d in range(2,isqrt(p)+1))
    result=[]
    for messages,slots in product((1,257,65793),(1,3)):
        for q in range(7,128):
            if (prime(q) and 1000*messages*slots*(6*q-5)<=q**6
                         and 100*messages*slots<=q**4):
                result.append(dict(messages=messages,variants=slots,q=q,
                                   primary=messages*slots*(6*q-5)/q**6,
                                   two_losses=messages*slots/q**4))
                break
    return result


def tiny():
    """Enumerate all observations of each shape for one length-6 three-word code."""
    q=7
    values=range(q)
    versions=range(3)
    # m=0, t=0,1,2. Identity external maps. Permuting indices transits each
    # shape, so frequency over observations equals probability over keys.
    result=[]
    for missing,ambiguous in ((0,0),(1,0),(1,1),(0,1),(2,0)):
        single=6-missing-ambiguous
        groups=[()]+list(combinations(values,2)) if ambiguous else [()]
        if ambiguous:
            groups=groups[1:]
        hit=0
        total=(q**single)*len(groups)
        for word in product(values,repeat=single):
            hist=Counter(word)
            for pair in groups:
                if missing+ambiguous==0:
                    match=sum(hist[t]>=5 for t in versions)
                else:
                    match=sum(hist[t]==single and (not pair or t in pair) for t in versions)
                assert match<=1
                hit+=match
        ratio={(0,0):(3*(6*q-5),q**6),(1,0):(3,q**5),(1,1):(6,q**5),
               (0,1):(6,q**6),(2,0):(3,q**4)}[missing,ambiguous]
        assert hit*ratio[1]==ratio[0]*total
        result.append(dict(missing=missing,ambiguous=ambiguous,hits=hit,total=total))
    return result


def repeated():
    results=[]
    for fresh,seed,data in product((False,True),(889601,889603,889607),
                                   (None,b"\x00",b"\x00\x00")):
        out=Counter()
        key=ge.GrammarKey.demo(seed)
        size=8*len(data or b"")
        for i in range(128):
            rng=np.random.default_rng([889609,seed,size,i])
            trial=ge.GrammarKey.demo([889613,seed,size,i]) if fresh else key
            row=ge.best(ge.Exercise(trial).proposals(data,rng=rng))
            out[row]+=1
        fail=out.pop(None,0)
        pairs=comb(out.total(),2)
        same=sum(comb(c,2) for c in out.values())
        results.append(dict(fresh=fresh,seed=seed,bits=size,unique=len(out),failed=fail,
                            same=same,pairs=pairs,collision=same/pairs if pairs else None))
    return results


def edits():
    result=Counter()
    for r in json.loads((HERE/"examples.json").read_bytes())[:24]:
        if not (item:=r["examples"]["best"]):
            result["failed"]+=1
            continue
        sender=writer(r["id"])
        target=specification(r["id"])
        row=r["candidates"][item["index"]]
        other=[(i+1)%ge.Q for i in row]
        for lang in ("en","ru"):
            tokens=re.findall(r"[^\W\d_]+",item[lang])
            alternatives = [k[lang] for vec in (row,other) for k in ge.concepts(vec)]
            alternatives.append("elsewhere" if lang=="en" else "снова")
            assert len(set(alternatives))==13 and not any(ge.extract(alternatives[-1]))
            def trial(mode,words):
                text=" ".join(words)
                y=sender.detect(text)
                assert y.detected and y.data==target
                result[mode]+=1
                x=sender.detect(text,exact=True)
                result[mode+"_exact"]+=x.detected and x.data==target
            for j in range(len(tokens)+1):
                if j<len(tokens):
                    trial("deletion",tokens[:j]+tokens[j+1:])
                for w in alternatives:
                    if j<len(tokens) and w.casefold()!=tokens[j].casefold():
                        trial("substitution",tokens[:j]+[w]+tokens[j+1:])
                    trial("insertion",tokens[:j]+[w]+tokens[j:])
    return result


def run():
    return dict(small=alphabet(),tiny=tiny(),repeated=repeated(),edits=edits())


if __name__=="__main__":
    report=run()
    print(report["small"],report["tiny"],report["edits"])
    Path(__file__).with_name("checks.json").write_text(json.dumps(report,indent=2)+"\n")
