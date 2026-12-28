"""Blind T1-F, ClockMark, KGW evaluation after the same one-word edits as B5a."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import gammaincc

from research.clock_race.controls import AdjacentRace,KGW
from research.clock_race.paired import ARMS,KEY,FROZEN,secret
from research.paired_prose.evaluate import quality,variants
from research.paired_prose.run import reader
from wassermark.clock_race import Classes, ClockRace
from wassermark.prose_token import ProseToken
from wassermark.wordcode import words, MIN_WORDS, lexical_text

CHANNELS=dict(hist='hist',first='hist',cluster='hist',direction='clockmark',energy='clockmark',pairs='kgw',z='kgw')
VIEWS=('clean','typed','forced','sub','ins','del','reverse')


class Measure:
    def __init__(self,tok,key=KEY):
        self.tok=tok
        self.race=ClockRace(Classes(tok),secret(key))
        self.adjacent=AdjacentRace(secret(key),np.random.default_rng(42))
        self.kgw=KGW(key)
        self.position=reader(tok,'absolute',key)

    def evaluate(self,ids,arm):
        scores={}
        if arm in ('plain','hist'):
            counts=Counter(c for t in ids if (c:=self.race.classes.code(t)))
            cost,first,_=self.race.intervals(counts)
            for name,clocks in [('hist',cost),('first',first)]:
                f=-np.log(-np.expm1(-np.asarray(clocks))).sum()
                scores[name]=float(gammaincc(len(clocks),f)) if clocks else 1.
            if counts:
                sizes=np.asarray([counts[c] for c in sorted(counts)])
                evidence=-np.log(-np.expm1(-np.asarray(cost)))
                total=np.add.reduceat(evidence,np.r_[0,sizes.cumsum()[:-1]])
                tails=gammaincc(sizes,total)
                with np.errstate(divide='ignore'):
                    scores['cluster']=float(gammaincc(len(sizes),-np.log(tails).sum()))
            else:
                scores['cluster']=1.
        if arm in ('plain','clockmark'):
            d=self.adjacent.detect(ids)
            scores.update(direction=d['direction'],energy=d['energy'])
        if arm in ('plain','kgw'):
            d=self.kgw.detect(ids)
            scores.update(pairs=d['pairs'],z=d['z'])
        return scores

    def row(self,r,ref):
        arm,text=r['arm'],r['text']
        q=quality(text,ref)
        q['complete']=q['complete'] and not r['incomplete_utf8'] and '\ufffd' not in text
        names=list(variants(text,self.position))+[('reverse',' '.join(reversed(words(text))))]
        scores={}
        start=time.process_time()
        for name,value in names:
            score=self.evaluate(self.position.ids(value),arm)
            if len(words(value))<MIN_WORDS:
                score={k:1. for k in score}
            scores[name]=score
        elapsed=time.process_time()-start
        if scores['clean']!=scores['typed']:
            raise AssertionError('lexical score changed after retyping')
        natural=self.tok.encode(text,add_special_tokens=False).ids
        for name,ids in [('native',natural),('internal',r['ids'])]:
            score=self.evaluate(ids,arm)
            scores[name]=score if len(words(text))>=MIN_WORDS else {k:1. for k in score}
        return dict(model=r['model'],source=r['source'],arm=arm,quality=q,
            key=r['key'],seed=r['seed'],sha256=hashlib.sha256(text.encode()).hexdigest(),
            decode_ms=1000*elapsed/len(names),scores=scores,tokenization_changed=natural!=r['ids'],
            time={k:r[k] for k in ['seconds','sampler','tokens','forwards','decisions',
                      'raced','aligned','unavailable','off_prefix','entropy','capped','incomplete_utf8']})


def summarize(rows,model):
    groups={a:[r for r in rows if r['arm']==a] for a in ARMS}
    quality_summary={}
    for arm,values in groups.items():
        def total(k):
            return sum(r['time'][k] for r in values)
        timing={k:total(k) for k in ('tokens','seconds','sampler','decisions','forwards','raced',
                'unavailable','off_prefix','capped','incomplete_utf8')}
        if arm=='hist':
            timing['aligned']=total('aligned')
        quality_summary[arm]=dict(n=len(values),**timing,
            mean_words=float(np.mean([r['quality']['words'] for r in values])),
            decode_median_ms=float(np.median([r['decode_ms'] for r in values])),
            ms_per_token=total('seconds')*1000/max(total('tokens'),1),
            changed=sum(v['tokenization_changed'] for v in values),
            **{k:sum(r['quality'][k] for r in values) for k in ['complete','answer','copied','repeated','nonempty']})
    metrics={}
    for alpha in (.01,.001):
        metrics[str(alpha)]={}
        for test,arm in CHANNELS.items():
            dest=metrics[str(alpha)][test]={}
            for view in VIEWS+('native','internal'):
                m=dest[view]={}
                for name,kind in [(arm,'tp'),('plain','fp')]:
                    matched=[(r['scores']['clean'][test]<=alpha,s[test]<=alpha)
                          for r in groups[name] for k,s in r['scores'].items() if k.split('_')[0]==view]
                    m[kind]=sum(int(hit) for b,hit in matched)
                    if kind=='tp':
                        m.update(n=len(matched),started=sum(int(b) for b,h in matched),
                                 retained=sum(int(b and h) for b,h in matched))
    calc=metrics['0.01']
    plain,hist=quality_summary['plain'],quality_summary['hist']
    checks=dict(nominal=calc['hist']['clean']['tp']>=6,
                forced=calc['hist']['forced']['tp']>=24,
                gain=calc['hist']['forced']['tp']-calc['direction']['forced']['tp']>=(6 if model=='fast' else -6),
                fluency=hist['complete']>=8,completion=hist['complete']>=plain['complete']-2,
                answer=hist['answer']>=plain['answer']-2)
    return dict(quality=quality_summary,metrics=metrics,conditions=checks,passed=all(checks.values()))


def run(models,source,folder,out,paired=None):
    original=[json.loads(line) for line in source.read_text().splitlines()]
    refs={r['source']:r for r in original}
    meta=json.loads((folder/'run.json').read_text())
    assert meta['data']==FROZEN==hashlib.sha256(source.read_bytes()).hexdigest()
    assert len(refs)==len(original)==12
    tok=ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    s=Measure(tok)
    result={'metadata':meta}
    if paired is not None:
        m=json.loads((paired/'run.json').read_text())
        result['meta_compatible']=m.keys()==meta.keys() and all(m[k]==v for k,v in meta.items() if k!='models')
    for model in ['ar','fast']:
        answers=list(map(json.loads,(folder/(model+'.jsonl')).read_text().splitlines()))
        assert len(answers)==len(ARMS)*len(refs)
        assert {(r['source'],r['arm']) for r in answers}=={(i,a) for i in refs for a in ARMS}
        rows=[]
        expected={r['source']:58000+i for i,r in enumerate(original)}
        for r in answers:
            assert r['model']==model and r['key']==KEY and len(r['ids'])==r['tokens']
            assert expected[r['source']]==r['seed']
            assert tok.decode(r['ids']).strip().rstrip('\ufffd')==r['text']
            if '\ufffd' in r['text']:
                raise ValueError('internal UTF-8 failure')
            rows.append(s.row(r,refs[r['source']]))
        result[model]=summarize(rows,model)
        if paired is not None:
            compare=list(map(json.loads,(paired/(model+'.jsonl')).read_text().splitlines()))
            controls={r['source']:r['ids'] for r in compare if r['arm']=='plain'}
            assert set(controls)==set(refs)
            result[model]['plain_identical']=sum(controls[r['source']]==r['ids'] for r in answers if r['arm']=='plain')
        print(model,result[model]['conditions'],flush=True)
        for test,d in result[model]['metrics']['0.01'].items():
            print(test,d['clean']['tp'],d['forced']['tp'],d['forced']['retained'],flush=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['models','source','folder','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--paired',type=Path)
    run(**vars(p.parse_args()))
