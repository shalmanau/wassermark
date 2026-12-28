"""Blind scores on generated text after deterministic, model-independent edits."""
from __future__ import annotations

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np
from scipy.special import gammaincc
from scipy.stats import hypergeom, norm

from research.qwen.prepare import normalize
from research.edit_alignment.edits import changes
from wassermark.wordcode import lexical_text, MIN_WORDS, words
from wassermark.prose_token import ProseToken, _unigram, VOCAB
from wassermark.exp_scan import detect
from .run import ARMS, FROZEN, KEY, reader


def grams(parts):
    return list(zip(parts,parts[1:],parts[2:]))


def quality(text,ref):
    src=normalize(ref['support']).split()
    answer=normalize(ref['answer'])
    literal=' '+answer+' ' in ' '+normalize(text)+' ' and bool(answer)
    output=normalize(text).split()
    tri=grams(output)
    reference=set(grams(src))
    shared=sum(g in reference for g in tri)/max(len(tri),1)
    segment=SequenceMatcher(None,src,output,autojunk=False).find_longest_match().size
    complete=bool(re.search(r'''[.?!][”"'’)]*\s*$''',text)) and bool(output)
    return dict(words=len(words(text)),answer=literal,nonempty=bool(output),complete=complete,
                repeated=len(set(tri))<len(tri),common=shared,copied=segment>=15)


def forced(text,reader):
    plain=lexical_text(text).split()
    length=len(reader.ids(text))
    for f in (10,30,50,70,90):
        if not plain:
            yield f'forced_{f}',text
            continue
        i=len(plain)*f//100
        for word in ('perhaps','particularly','photosynthesis','it'):
            s=' '.join(plain[:i]+[word]+plain[i+1:])
            if len(reader.ids(s))!=length:
                yield f'forced_{f}',s
                break
        else:
            raise ValueError('no alternative with a different token length')


def variants(text,reader):
    if len(words(text))>=3:
        for name,_,s in changes(text):
            yield name,s
    else:
        yield 'clean', text
        yield 'typed', lexical_text(text)
        for name in ['ins','del','sub']:
            for f in (10,30,50,70,90):
                yield f'{name}_{f}',text
    yield from forced(text,reader)


def score_exp(ids,race):
    u=np.array([race.uniform(j,i) for j,i in enumerate(ids)])
    return float(gammaincc(len(u),-np.log1p(-u).sum())) if len(u) else 1.


class Scorer:
    def __init__(self,tok,key):
        self.tok=tok
        self.key=key
        self.absolute=reader(tok,'absolute',key)
        self.local=reader(tok,'local',key)
        self.green=(_unigram(key)>0).astype(int)

    def uni(self,ids):
        ids=np.asarray([i for i in ids if 0<=i<VOCAB],dtype=int)
        if not len(ids):
            return 1.,1.
        unique=np.unique(ids)
        h=int(self.green[unique].sum())
        p=float(hypergeom.sf(h-1,VOCAB,VOCAB//2,len(unique)))
        z=(self.green[ids].sum()-.5*len(ids))/(.5*np.sqrt(len(ids)))
        return p,float(norm.sf(z))

    def scores(self,s,method):
        refusal=len(words(s))<MIN_WORDS
        outcome={}
        ids=self.absolute.ids(s)
        if method in ('unigram','plain'):
            outcome['unigram'],outcome['unigram_z']=self.uni(ids)
        if method in ('absolute','plain'):
            d=detect(self.absolute,s,presence=True)
            outcome.update(absolute=d.p_abs,scan=d.p)
        if method in ('raw','plain'):
            outcome['raw']=score_exp(ids,self.absolute)
        if method in ('local','plain'):
            d=self.local.detect(s)
            outcome['local']=float(gammaincc(d['units'],d['s1'])) if d['units'] else 1.
        if refusal:
            return {k:1. for k in outcome}
        return outcome

    def natural(self,r):
        ids=self.tok.encode(r['text'],add_special_tokens=False).ids
        small=len(words(r['text']))<MIN_WORDS
        def p(t):
            return 1. if small else t
        return dict(raw_text=p(score_exp(ids,self.absolute)),raw_actual_ids=p(score_exp(r['ids'],self.absolute)),
                   unigram_text=p(self.uni(ids)[0]),tokenization_changed=ids!=r['ids'])

    def measure(self,r,ref):
        arm,text=r['arm'],r['text']
        q=quality(text,ref)
        q['complete']=q['complete'] and not r['incomplete_utf8'] and '\ufffd' not in text
        scores={}
        tic=time.process_time()
        for name,v in variants(text,self.absolute):
            scores[name]=self.scores(v,arm)
        if scores['clean']!=scores['typed']:
            raise AssertionError('normalization changed scores')
        return dict(source=r['source'],model=r['model'],arm=arm,key=r['key'],
           digest=hashlib.sha256(text.encode()).hexdigest(),quality=q,natural=self.natural(r),
           time={k:r[k] for k in ['seconds','sampler','tokens','forwards','decisions','unavailable','entropy','capped','incomplete_utf8']},
           decode_ms=1000*(time.process_time()-tic)/len(scores),scores=scores)


def summary(rows):
    by=defaultdict(list)
    for r in rows:
        by[r['arm']].append(r)
    quality={}
    for arm,data in by.items():
        total=lambda k:sum(r['time'][k] for r in data)
        counts={k:sum(r['quality'][k] for r in data) for k in ['nonempty','complete','answer','repeated','copied']}
        quality[arm]=dict(n=len(data),**counts,mean_words=np.mean([r['quality']['words'] for r in data]),
             mean_fraction_shared=np.mean([r['quality']['common'] for r in data]),
             **{k:total(k) for k in ['tokens','seconds','sampler','decisions','forwards','unavailable','capped','incomplete_utf8']},
             tokenization_changed=sum(r['natural']['tokenization_changed'] for r in data),
             ms_per_token=total('seconds')*1000/max(total('tokens'),1))
    groups={}
    for alpha in (.01,.001):
        metrics={}
        for test,source in [('local','local'),('scan','absolute'),('absolute','absolute'),
                            ('raw','raw'),('unigram','unigram'),('unigram_z','unigram')]:
            counts={}
            for action in ['clean','typed','sub','forced','ins','del']:
                d={}
                for arm,field in [(source,'tp'),('plain','fp')]:
                    pairs=[(row['scores']['clean'][test]<=alpha,s[test]<=alpha)
                           for row in by[arm] for key,s in row['scores'].items() if key.split('_')[0]==action]
                    d['n']=len(pairs)
                    d[field]=sum(v for b,v in pairs)
                    if field=='tp':
                        d['started']=sum(b for b,v in pairs)
                        d['retained']=sum(b and v for b,v in pairs)
                counts[action]=d
            metrics[test]=counts
        for test in ('raw_text','raw_actual_ids','unigram_text'):
            source='unigram' if test.startswith('unigram') else 'raw'
            metrics[test]={'clean':dict(n=len(by[source]),tp=sum(r['natural'][test]<=alpha for r in by[source]),
                                          fp=sum(r['natural'][test]<=alpha for r in by['plain']))}
        groups[str(alpha)]=metrics
    gates={}
    for test,arm in [('local','local'),('scan','absolute')]:
        m=groups['0.01']
        conditions=dict(nominal=m[test]['clean']['tp']>=6,change=m[test]['forced']['tp']>=20,
                        gain=m[test]['forced']['tp']-m['absolute']['forced']['tp']>=6,
                        fluency=quality[arm]['complete']>=8,
                        completion=quality[arm]['complete']>=quality['plain']['complete']-2,
                        answer=quality[arm]['answer']>=quality['plain']['answer']-2)
        gates[test]=dict(conditions,passed=all(conditions.values()))
    return dict(quality=quality,metrics=groups,gates=gates)


def run(models,source,folder,out):
    inputs={r['source']:r for r in map(json.loads,source.read_text().splitlines())}
    meta=json.loads((folder/'run.json').read_text())
    assert meta['data']==FROZEN==hashlib.sha256(source.read_bytes()).hexdigest()
    tok=ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    s=Scorer(tok,KEY)
    result={'metadata':meta}
    for model in ['ar','fast']:
        answers=list(map(json.loads,(folder/(model+'.jsonl')).read_text().splitlines()))
        assert len(answers)==len(ARMS)*len(inputs)
        assert {(r['source'],r['arm']) for r in answers}=={(i,a) for i in inputs for a in ARMS}
        rows=[]
        for r in answers:
            assert r['model']==model and r['key']==KEY and len(r['ids'])==r['tokens']
            assert tok.decode(r['ids']).strip().rstrip('\ufffd')==r['text']
            if '\ufffd' in r['text']:
                raise ValueError('internal UTF-8 failure')
            rows.append(s.measure(r,inputs[r['source']]))
        result[model]=summary(rows)
        print(model,result[model]['gates'],flush=True)
        for a,b in result[model]['metrics']['0.01'].items():
            print(a,b['clean']['tp'],b.get('forced',{}).get('tp'),flush=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['models','source','folder','out']:
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
