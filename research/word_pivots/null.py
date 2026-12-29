"""Preregistered null check, plus bit-for-bit scalar/vector agreement."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

from wassermark.lexical_pivot import M, WEIGHTS, Lexicon, Table, sample_key
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import cutoffs
from .batch import ALPHAS, Matrix

HERE = Path(__file__).parent
TEXTS = (
    "Почему школьный проект стоит хранить в двух разных местах и как проверить обе копии перед сдачей",
    ("A longer version of the same word and a longer variant of the same words "
     "and a longish version of the same wording and a longer variation of the same wording "
     "and a longer version of the same words again"),
)


def make(lex,text,weights,n,rng,*,actual=False,boundary=False):
    terms,edges = lex.edges(text)
    if actual:
        keys = [sample_key(rng.bytes(32)) for _ in range(n)]
    values = {}

    def table(feature):
        if feature not in values:
            if actual:
                v = np.array([k(feature) for k in keys],dtype=np.int64)
            elif boundary:
                v = rng.choice([0,M-1,*cutoffs(3)],size=n)
            else:
                v = rng.integers(M,size=n)
            values[feature] = v
        return values[feature]
    obj = Matrix(terms,edges,weights,table)
    out = obj.evaluate(n)
    for i in range(min(n,24)):
        proof = Table(terms,edges,weights,lambda e:int(values[e][i])).certificate()
        evidence = [proof.clean,proof.deletion,proof.substitution,proof.insertion,proof.worst]
        assert np.array_equal(out[:,:,i],np.array(evidence)[None,:]<=np.array(ALPHAS)[:,None])
    return out


def check(lex):
    rng = np.random.default_rng(501031)
    results = []
    for i,text in enumerate(TEXTS):
        for mode,weights in WEIGHTS.items():
            make(lex,text,weights,24,rng,boundary=True)
            out = make(lex,text,weights,32768,rng)
            for level,alpha in enumerate(ALPHAS):
                hits = int(out[level,0].sum())
                p = binomtest(hits,32768,alpha,alternative="greater").pvalue
                results.append(dict(text=i,mode=mode,alpha=alpha,count=hits,n=32768,excess_p=p))
    actual = make(lex,TEXTS[0],WEIGHTS["W"],2048,rng,actual=True)
    return dict(passed=bool(min(z['excess_p'] for z in results)>=.01/12),
                probabilities=results,real_keys=dict(n=2048,hits=actual[:,0].sum(axis=1).tolist()))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tok')
    args = cli.parse_args()
    data = check(Lexicon(vocabulary(args.tok)))
    print(data['passed'],data['real_keys'],[v['count'] for v in data['probabilities']])
    (HERE/'null.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
