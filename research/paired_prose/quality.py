"""Match the locked quality ratings and score one blind editorial change per answer."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from research.paired_prose.edited import data
from research.paired_prose.evaluate import Scorer
from research.paired_prose.run import KEY
from research.clock_race.measure import Measure
from wassermark.wordcode import MIN_WORDS, words
from wassermark.prose_token import ProseToken


class Paired:
    def __init__(self,tok):
        self.b5=Scorer(tok,KEY)
        self.t1=Measure(tok)

    def evaluate(self, text, arm):
        ids=self.b5.absolute.ids(text)
        score=self.b5.scores(text,arm)
        if arm in ('plain','clockmark','hist','kgw'):
            z=self.t1.evaluate(ids,arm)
            if len(words(text))<MIN_WORDS:
                z={k:1. for k in z}
            score.update(z)
        return score,len(ids)


def group(rows, labels):
    by=defaultdict(list)
    for r in rows:
        by[r['arm']].append(r)
    quality={}
    for arm,group in by.items():
        joint=Counter((s['facts'],s['language']) for s in group)
        quality[arm]=dict(n=len(group),facts=sum(s['facts']==2 for s in group),
                          language=sum(s['language']==2 for s in group),strict=joint[2,2],
                          level=[[joint[f,l] for l in range(3)] for f in range(3)],
                          changed=sum(s['length'] for s in group),
                          ids=[s['id'] for s in group])
    metrics={}
    for alpha in (.01,.001):
        metrics[str(alpha)]={}
        for test,source in labels.items():
            dest=metrics[str(alpha)][test]={}
            for arm,tag in [(source,'marked'),('plain','plain')]:
                if arm not in by or test not in by[arm][0]['clean']:
                    continue
                z=by[arm]
                before=np.array([s['clean'][test]<=alpha for s in z])
                after=np.array([s['edited'][test]<=alpha for s in z])
                valid=np.array([s['language']==2 and s['facts']==2 for s in z])
                different=np.array([s['length'] for s in z])
                def counts(mask):
                    return dict(n=int(mask.sum()),before=int(sum(before&mask)),after=int(sum(after&mask)),
                                retained=int(sum(before&after&mask)),gained=int(sum(~before&after&mask)),
                                lost=int(sum(before&~after&mask)),strict_after=int(sum(after&valid&mask)))
                dest[tag]=dict(**counts(np.ones(len(z),dtype=bool)), changed=counts(different),
                               hits=[s['id'] for s,v in zip(z,after) if v])
    return dict(quality=quality,metrics=metrics)


LABELS=dict(local='local',absolute='absolute',scan='absolute',raw='raw',unigram='unigram',
         unigram_z='unigram',hist='hist',first='hist',cluster='hist',
         direction='clockmark',energy='clockmark',pairs='kgw',z='kgw')


def run(root,source,models,out,dmark=None):
    labels=dict(LABELS)
    extra={}
    if dmark:
        official=json.loads(dmark.read_bytes())
        assert official['data']=='acf67e36fdf79d9b89091d71653ea732196e57451cbaba765103992930987bf5'
        extra={r['id']:r for r in official['rows']}
        assert len(extra)==36
        labels.update(native='native',logit='logit')
    tok=ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    score=Paired(tok)
    trials=defaultdict(list)
    for i,r,a,edit in data(root,source):
        arm,model=r['arm'],r['model']
        before,n=score.evaluate(r['text'],arm)
        after,m=score.evaluate(edit,arm)
        if i in extra:
            for dst,name in [(before,'original'),(after,'edited')]:
                p=float(ndtr(-extra[i][name])) if len(words(edit))>=MIN_WORDS else 1.
                for field in ('native','logit'):
                    if arm in (field,'plain'):
                        dst[field]=p
        trials[model].append(dict(id=i,arm=arm,clean=before,edited=after,
                                   facts=a['facts'],language=a['language'],length=n!=m))
    overall={}
    for model in ('ar','fast'):
        tests={k:v for k,v in labels.items() if model=='fast' or v not in ('native','logit')}
        z=overall[model]=group(trials[model],tests)
        print(model,flush=True)
        for test,item in z['metrics']['0.01'].items():
            m=item['marked']
            print(test,m['before'],m['after'],m['retained'],m['changed']['n'],m['strict_after'],
                  item['plain']['after'],flush=True)
    stats=dict(ratings_sha256=hashlib.sha256(Path(__file__).with_name('ratings.json').read_bytes()).hexdigest(),
               cuda_edits=bool(dmark),**overall)
    out.write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','source','models','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--dmark',type=Path)
    run(**vars(p.parse_args()))
