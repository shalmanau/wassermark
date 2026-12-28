"""Local addresses, no source-aware synchronization; audit edits fixed separately."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.special import gammaincc
from wassermark.local_race import LocalRace
from wassermark.prose_token import ProseToken
from wassermark.wordcode import MIN_WORDS, words
from .edits import changes


def confidence(reader,text,bit):
    t=time.process_time()
    d=reader.detect(text)
    if bit is None:
        p=float(gammaincc(d['units'],d['s1'])) if d['count']>=MIN_WORDS else 1.
        correct=True
    else:
        p=d['p']
        correct=bit==d['guess']
    return dict(p=p,correct=correct,units=d['units'],count=d['count'],ms=1000*(time.process_time()-t))


def test_edit(a,text):
    before=a['replacement']['before']
    after=a['replacement']['after']
    edit,n=re.subn(r'(?<![А-Яа-яЁёa-zA-Z])'+re.escape(before)+r'(?![А-Яа-яЁёa-zA-Z])',after,text)
    assert n==1 and len(words(edit))==len(words(text))
    assert sum(x!=y for x,y in zip(words(text),words(edit)))==1
    return edit


def run(models,folder,out):
    tok=ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    aud=json.loads((Path(__file__).parents[1]/'live/L4_audit.json').read_text())
    review={q['sha256']:q for q in aud['rows']}
    rows=[]
    for p in sorted(folder.glob('*-detailed.json')):
        r=json.loads(p.read_bytes())
        bit=r['generator']['bit']
        key=r['key']
        text=r['text']
        assert r['sha256']==hashlib.sha256(text.encode()).hexdigest()
        a=review[r['sha256']]
        reader=LocalRace(tok,np.random.default_rng([8,key]).bytes(32))
        inputs={name:s for name,_,s in changes(text)}
        inputs['meaning']=test_edit(a,text)
        scores={name:confidence(reader,v,bit) for name,v in inputs.items()}
        assert scores['typed']['p']==scores['clean']['p']
        rows.append(dict(question=r['question'],key=key,bit=bit,sha256=r['sha256'],code=a['code'],
                    audit_error=a['major_factual_error'] or a['language_damage'],
                    generator=r['generator'],scores=scores))
    assert len(rows)==len(review)==8
    summary={}
    for channel in ['presence','bit','both']:
        data=[r for r in rows if channel=='both' or (r['bit'] is None)==(channel=='presence')]
        summary[channel]={'content_error':sum(r['audit_error'] for r in data)}
        for alpha in [.01,.001,(.01-24/4093)/2]:
            result={}
            for action in ['clean','typed','meaning','sub','del','ins']:
                trials=[(r['scores']['clean'],d) for r in data for name,d in r['scores'].items()
                        if name.split('_')[0]==action]
                def hit(d):
                    return d['correct'] and d['p']<=alpha
                result[action]=dict(n=len(trials),tp=sum(hit(d) for b,d in trials),
                           wrong=sum(not d['correct'] and d['p']<=alpha for b,d in trials),
                           started=sum(hit(b) for b,d in trials),
                           retained=sum(hit(b) and hit(d) for b,d in trials),
                           changed_bpe=sum(b['units']!=d['units'] for b,d in trials))
            summary[channel][str(alpha)]=result
            print(channel,round(alpha,6),' '.join(f"{k} {v['tp']}/{v['n']} ({v['retained']}/{v['started']})"
                   for k,v in result.items() if k!='typed'))
    out.write_text(json.dumps(dict(metrics=summary,records=rows),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['models','folder','out']:
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
