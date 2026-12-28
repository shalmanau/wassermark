"""Small checksum-pinned tokenizer check of all edit bounds before T3-P."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.special import gammaincc
from scipy.stats import binom

from wassermark.clock_race import Classes, ClockRace
from wassermark.count_mark import CountMark,Certificate,binomial_upper
from wassermark.prose_token import ProseToken
from wassermark.wordcode import words, MIN_WORDS

PARAGRAPHS=(
    'Холодной ночью роса оседает на траве. Утром роса быстро исчезает.',
    'High over the Earth many gases shine when charged particles arrive.',
    'The longer the word the more tokens the tokenizer may need to describe it.',
    'Солнце над водой светит ярко и отражается в воде. Лёд покрывает воду зимой.',
    'Первая повторяется. Первая повторяется, первая повторяется, первая повторяется ещё раз.',
    'When water freezes it freezes from the top in cold lakes.',
)
REPLACE=('земля','the','наэлектризованный','оказалось','tree','ярко','unpredictable','photosynthesis','ночью')


def tail(reader,text):
    if len(words(text))<MIN_WORDS:
        return 1.
    if isinstance(reader,CountMark):
        return reader.detect(text)['p']
    c,_,_=reader.intervals(reader.classes.histogram(text))
    return float(gammaincc(len(c),-np.log(-np.expm1(-np.asarray(c))).sum())) if c else 1.


def verify(cert,race,t):
    b=cert.check(race,t)
    count=Counter()
    w=words(t)
    def check(v,limit,key):
        if tail(race,' '.join(v))>limit+1.e-14:
            raise AssertionError('unsafe bound for '+key)
        count[key]+=1
    check(w,b['p'],'clean')
    for i in range(len(w)+1):
        if i<len(w):
            check(w[:i]+w[i+1:],b['deletion'],'delete')
        for s in REPLACE:
            k=len(cert.tok.encode((' ' if i else '')+s,add_special_tokens=False).ids)
            if k>6:
                continue
            j=next(z for z in [1,3,6] if k<=z)
            check(w[:i]+[s]+w[i:],b['insert'][j],'insert')
            if i<len(w):
                check(w[:i]+[s]+w[i+1:],b['replace'][j],'replace')
    return count


def run(models,out):
    cls=Classes(ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok)
    cert=Certificate(cls)
    rng=np.random.default_rng(41108)
    result={}
    for method in ['one_fifth','half','T1']:
        total=Counter()
        for trial in range(6):
            key=rng.bytes(32)
            r=ClockRace(cls,key) if method=='T1' else CountMark(cls,key,5 if method=='one_fifth' else 2)
            for s in PARAGRAPHS:
                total.update(verify(cert,r,s))
        result[method]=dict(total)
    # Forty-eight independent observations per fixed input. Do not use the
    # number of correlated edits as the number of independent key trials.
    n=48
    report={}
    for d in [5,2]:
        repetitions=12000
        hits=[]
        for _ in range(repetitions):
            reader=CountMark(cls,rng.bytes(32),d)
            hits.append(sum(reader.indicator(b'word',k) for k in range(n)))
        tails=np.array([binomial_upper(n,s,d) for s in hits])
        metrics={}
        for alpha in (.01,.001):
            cutoff=int(binom.isf(alpha,n,1/d))+1
            theoretical=float(binom.sf(cutoff-1,n,1/d))
            observed=int((tails<=alpha).sum())
            metrics[str(alpha)]=dict(n_keys=repetitions,n=n,cutoff=cutoff,rate=theoretical,hits=observed)
            if binom.sf(observed-1,repetitions,alpha)<1.e-4:
                raise AssertionError('check null calibration')
        report[str(d)]=metrics
    print(result,report,flush=True)
    out.write_text(json.dumps(dict(seed=41108,checks=result,null=report),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',type=Path)
    p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))
