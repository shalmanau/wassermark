"""Fixed R1h replacements at every position, plus unprotected edits."""
from collections import Counter
import argparse
from itertools import combinations
import json
from pathlib import Path
import numpy as np

from research.syndrome_words.pilot import summarize, LENGTHS, source, FROZEN, SEEDS, CASES
from research.syndrome_words.edits import verdict
from research.rewriting.editorial import rewritten, render
from wassermark.sentence_payload import SentencePayload, WIDTHS, segments
from wassermark.word_payload import BinaryBasis
from wassermark.wordcode import words


def ranks(reader, src):
    p = reader.prepare(src)
    a, b = BinaryBasis(), BinaryBasis()
    before = 0
    ranks = []
    for n in LENGTHS:
        end = sum(map(len, src[:n]))
        for j in range(before, end):
            a.add(p.columns[j] % (1<<reader.short), j)
            b.add(p.columns[j], j)
        before = end
        ranks.append((a.rank, b.rank))
    assert ranks[-1] == (p.rank(8), p.rank(16))
    return ranks


def edits(src, alt):
    for n in (1, 2):
        for positions in combinations(range(len(src)), n):
            changed = src.copy()
            for i in positions:
                changed[i] = alt[i]
            yield f"R1h-{n}", " ".join(changed)
    # A reproducible sample with replacement of triples immediately outside the stronger guarantee.
    rng=np.random.default_rng(411)
    for i in rng.choice(len(src), size=64):
        changed=src.copy()
        for j in (i,(i+1)%len(src),(i+2)%len(src)):
            changed[j]=alt[j]
        yield "three", " ".join(changed)
    yield "all", " ".join(alt)
    yield "stripped", " ".join(words(" ".join(src)))
    yield "typed", "  ".join(" ".join(words(s)).upper()+"." for s in src)
    for i in range(len(src)):
        yield "dropped", " ".join(src[:i]+src[i+1:])
        yield "added", " ".join(src[:i]+["Об этом часто спрашивают дети."]+src[i:])
        if i+1<len(src):
            yield "merged", " ".join(src[:i]+[" ".join(words(src[i]))]+src[i+1:])
    yield "added", " ".join(src+["Об этом часто спрашивают дети."])


def test(src, alt, mode, alpha, codec=SentencePayload):
    checks, attempts = {}, []
    for seed in SEEDS:
        key=np.random.default_rng([72819,seed]).bytes(39)
        r=codec(key[:38], protection=mode, alpha=alpha)
        p=r.prepare(src)
        for bits,v in CASES:
            out=p.encode(v,bits=bits)
            row=dict(seed=seed,bits=bits,value=v,rank=p.rank(bits),written=out is not None)
            attempts.append(row)
            if out is None:
                continue
            row.update(changed=len(out.changed),words=len(words(out.text)))
            before=render(src,out)
            assert len(segments(out.text))==len(before)
            for name,text in edits(before,alt):
                answer=verdict(r,text,bits,v)
                checks.setdefault(name,Counter())[answer]+=1
                if name in ("typed","R1h-1") or (name=="R1h-2" and r.t==2):
                    assert answer=="right"
    return dict(attempts=attempts,checks=checks,
                written=sum(z["written"] for z in attempts))


def run(out):
    src,alt=source(),rewritten()
    assert len(segments(" ".join(alt)))==len(src)==21
    rng=np.random.default_rng(85401)
    keys=[rng.bytes(39)[:38] for _ in range(256)]
    result=dict(source=FROZEN,seed=85401,keys=len(keys))
    for mode,alpha in WIDTHS:
        raw = np.array([ranks(SentencePayload(k,protection=mode,alpha=alpha), src) for k in keys])
        d,D=WIDTHS[mode,alpha]
        g=result[f"{mode}-{alpha}"]=test(src,alt,mode,alpha)
        g["results"]=[{"sentences":n,"8":summarize(raw[:,j,0],d),"16":summarize(raw[:,j,1],D)}
                      for j,n in enumerate(LENGTHS)]
        print(mode, alpha, g["written"], [round(w["16"]["coverage"],4) for w in g["results"]],
              {k:dict(z) for k,z in g["checks"].items()},flush=True)
    main=result["one-0.001"]
    result["pass"]=main["results"][-1]["16"]["coverage"]>=.95 and main["written"]>=.9*27
    print("gate",result["pass"])
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
