"""Measure predeclared short versus detailed prompts, without prefix selection."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from research.length.generate import META, LIMIT, KEYS, ARMS
from research.paired_prose.evaluate import Scorer, quality, variants
from research.clock_race.measure import Measure
from wassermark.wordcode import MIN_WORDS, words
from wassermark.prose_token import ProseToken

TESTS=dict(local='local',absolute='absolute',scan='absolute',direction='clockmark',
        energy='clockmark',pairs='kgw',z='kgw')
SIZES=(32,64,96,128,160)
VIEWS=('clean','typed','forced','sub','ins','del','native')


class Study:
    def __init__(self,tok,key):
        self.b5=Scorer(tok,key)
        self.t1=Measure(tok,key)

    def evaluate(self, text, arm, native=False):
        before=self.b5.absolute.ids(text)
        plain=arm=='plain'
        if native:
            ids=self.b5.absolute.tok.encode(text,add_special_tokens=False).ids
        else:
            ids=before
        scores={}
        if plain or arm in ('local','absolute'):
            # Both projected readers are defined on canonical lexical events.
            # Their raw-text input is canonicalized by design.
            x=self.b5.scores(text,arm)
            scores.update({key:v for key,v in x.items() if key in TESTS})
        if plain or arm in ('clockmark','kgw'):
            z=self.t1.evaluate(ids,arm)
            scores.update({k:v for k,v in z.items() if k in TESTS})
        if len(words(text))<MIN_WORDS:
            return {k:1. for k in scores}
        return scores

    def row(self,r,ref):
        arm,text=r['arm'],r['text']
        q=quality(text,ref)
        q['complete']=q['complete'] and not r['incomplete_utf8'] and '\ufffd' not in text
        scores={name:self.evaluate(t,arm) for name,t in variants(text,self.b5.absolute)}
        if scores['clean']!=scores['typed']:
            raise ValueError('retyping changed a score')
        scores['native']=self.evaluate(text,arm,True)
        terms=words(text)
        for n in SIZES:
            if len(terms)>=n:
                scores['p'+str(n)]=self.evaluate(' '.join(terms[:n]),arm)
        return dict(model=r['model'],source=r['source'],arm=arm,key=r['key'],
           instruction=r['instruction'],quality=q,scores=scores,
           time={k:r[k] for k in ('tokens','seconds','sampler','forwards','decisions',
                  'unavailable','entropy','capped','incomplete_utf8')})


def metrics(group):
    by=defaultdict(list)
    for r in group:
        by[r['arm']].append(r)
    quality_info={}
    for arm,items in by.items():
        def total(k):
            return sum(r['time'][k] for r in items)
        def avg(k):
            return float(np.mean([r['quality'][k] for r in items]))
        lengths = [r['quality']['words'] for r in items]
        decisions=total('decisions')
        summary=dict(n=len(items),median_words=float(np.median(lengths)),mean_words=avg('words'),
            length=lengths,seconds=total('seconds'),tokens=total('tokens'),decisions=decisions,
            ms_per_token=total('seconds')*1000/max(1,total('tokens')),
            sampler_seconds=total('sampler'),unavailable=total('unavailable'),
            entropy=sum(r['time']['entropy']*r['time']['decisions'] for r in items)/max(1,decisions),
            cap=total('capped'),forwards=total('forwards'),bad_utf=total('incomplete_utf8'))
        quality_info[arm]=dict(summary,**{k:sum(r['quality'][k] for r in items)
                                       for k in ('answer','complete','nonempty','copied','repeated')})
    levels={}
    for alpha in (.01,.001):
        m=levels[str(alpha)]={}
        for test,arm in TESTS.items():
            dest=m[test]={}
            for view in VIEWS+tuple(f'p{n}' for n in SIZES):
                test_result=dest[view]={}
                for tag,source in [('marked',arm),('plain','plain')]:
                    groups=[[(r['scores']['clean'][test]<=alpha,v[test]<=alpha)
                            for k,v in r['scores'].items() if k.split('_')[0]==view] for r in by[source]]
                    events=[e for group in groups for e in group]
                    test_result[tag]=dict(n=len(events),hit=sum(a for _,a in events),
                        before=sum(b for b,_ in events),retained=sum(b and a for b,a in events),
                        by_prompt=[sum(a for _,a in group) for group in groups])
    return dict(quality=quality_info,levels=levels)


def gate(m):
    q=m['long']['quality']
    l,p=q['local'],q['plain']
    previous=m['short']['quality']['local']['median_words']
    def mark(kind,view):
        return m[kind]['levels']['0.01']['local'][view]['marked']['hit']
    a,b=mark('long','forced'),mark('short','forced')
    return dict(length=l['median_words']>=previous*1.5, original=mark('long','clean')>=4,
                     edit=a>=18, gain=a-b>=5 or min(a,b)>=24,
                     complete=l['complete']>=max(4,p['complete']-1),
                     answer=l['answer']>=max(4,p['answer']-1),
                     time=l['ms_per_token']<=1.15*p['ms_per_token'])


def run(folder, data, models, out):
    info=json.loads((folder/'run.json').read_bytes())
    assert info['data']==META['files']['pilot'] and info['limit']==LIMIT
    assert hashlib.sha256(data.read_bytes()).hexdigest()==info['data']['sha256']
    refs={r['source']:r for r in map(json.loads,data.read_text().splitlines())}
    assert [info[k] for k in ('short','long')]==[META[k] for k in ('short','long')]
    tok=ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    study={key:Study(tok,key) for key in KEYS}
    record=dict(metadata=info)
    for model in ('ar','fast'):
        answers=list(map(json.loads,(folder/(model+'.jsonl')).read_text().splitlines()))
        expected=[(k,i,arm) for k in ['short','long'] for i in refs for arm in ARMS]
        answer={(r['instruction'],r['source'],r['arm']):r for r in answers}
        assert len(answer)==len(answers)==len(expected) and set(answer)==set(expected)
        result=record[model]={}
        for kind in ('short','long'):
            stats=[]
            for j,(source,ref) in enumerate(refs.items()):
                for arm in ARMS:
                    r=answer[kind,source,arm]
                    assert r['model']==model and r['seed']==97700+j and r['key']==KEYS[j%3]
                    assert r['tokens']==len(r['ids'])<=LIMIT
                    assert tok.decode(r['ids']).strip().rstrip('\ufffd')==r['text']
                    stats.append(study[r['key']].row(r,ref))
            result[kind]=metrics(stats)
            print(model,kind,flush=True)
            for test,scores in result[kind]['levels']['0.01'].items():
                print(test,*[scores[k]['marked']['hit'] for k in ('clean','forced','sub','del','ins')])
        print(model,gate(result),flush=True)
        result['gate']=gate(result)
    out.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','data','models','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
