"""Integrity, blind packet and conditional scoring for D5c."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import time

import numpy as np
from tokenizers import Tokenizer

from research.fast_quality.draft import ARMS, FROZEN, KEYS, LIMIT, MODEL, SYSTEM, payload, prompts, instruction
from research.paired_prose.evaluate import quality, variants
from research.qwen7.evaluate import Decision, outcomes
from research.walsh_clock.answers import check, digest, lines, TOKENIZER
from research.walsh_clock.r2s import secret
from wassermark.prose_payload import ProsePayload,select
from wassermark.wordcode import MIN_WORDS


def groups():
    rng=np.random.default_rng(55711)
    return [[(i,a) for a in rng.permutation(ARMS).tolist()] for i in range(6)]


def packet(qs,records,out):
    out.mkdir(parents=True,exist_ok=True)
    for i,(q,group) in enumerate(zip(qs,groups(),strict=True)):
        series=[f"{i+1} {q['prompt']} / {q['answer']}",q['support']]
        for j,key in enumerate(group,1):
            series.append(str(j)+' '+records[key]['text'].replace('\n',' ').replace('\r',' '))
        (out/f'{i+1:02}.txt').write_text('\n'.join(series)+'\n')


def ratings(path):
    rows=[line.split() for line in path.read_text().splitlines() if line.strip()]
    check(len(rows)==6 and all(len(r)==4 and all(len(s)==3 and set(s)<=set('012') for s in r)
                                for r in rows), 'Expected six rows of four R2Q grades')
    return {key:s for keys,row in zip(groups(),rows,strict=True) for key,s in zip(keys,row,strict=True)}


def load(tokenizer,data,folder):
    check(digest(tokenizer)==TOKENIZER, 'Different tokenizer')
    tok=Tokenizer.from_file(str(tokenizer))
    meta=json.loads((folder/'run.json').read_text())
    qs=prompts(data)
    expected=dict(data=FROZEN,model=MODEL,system=SYSTEM,keys=list(KEYS),
                  arms=list(ARMS),temp=.5,threshold=.9,top=64,subblock=8,limit=LIMIT,n=24,
                  prompt_lengths=[len(instruction(tok,q)) for q in qs])
    check(all(meta[k]==v for k,v in expected.items()),'Incomplete or different D5c profile')
    order=[(i,a) for i in range(6) for a in np.random.default_rng([55691,i]).permutation(ARMS).tolist()]
    records={}
    for (i,a),r in zip(order,lines(folder/'fast.jsonl'),strict=True):
        n=len(r['ids'])
        raw=tok.decode(r['ids']).strip()
        target=(8,payload(i)) if a=='local8' else (0,None)
        check(r['source']==qs[i]['source'] and r['model']=='fast' and r['arm']==a
              and r['seed']==58600+i and r['key']==KEYS[i%3] and (r['bits'],r['payload'])==target
              and raw.rstrip('\ufffd')==r['text'] and r['incomplete_utf8']==(raw!=r['text'])
              and r['tokens']==n<=LIMIT and r['capped']==(n==LIMIT)
              and r['prompt_tokens']==meta['prompt_lengths'][i] and n<=r['decisions']+r['fixed_boundary']
              and 0<=r['draft_matches']<=r['tentative']<=r['filled']<=r['unavailable']<=r['decisions']
              and r['draft_matches']<=r['aligned']<=min(r['raced'],r['units'])
              and (a=='draft' or not r['filled']) and 0<=r['hidden_entropy']<=r['raw_entropy'],
              'D5c output mismatch')
        records[i,a]=r
    return tok,qs,meta,records


def predictions(c,r):
    expected=(r['bits'],r['payload'])
    combined=select(c,alpha=.01)
    match=r['arm']!='plain' and (combined.bits,combined.value)==expected
    results={'joint':Decision(combined.p if combined.detected else 1.,match and combined.detected,
                              combined.reason=='tie')}
    for k in ((0,8) if r['arm']=='plain' else (r['bits'],)):
        d=c[k]
        yes=r['arm']!='plain' and (k==0 or d.guess==r['payload'])
        bits=8-(d.guess^r['payload']).bit_count() if k==8 and r['arm']=='local8' else None
        name='declared' if r['arm']!='plain' else 'only'+str(k)
        results[name]=Decision(d.p if d.tied==1 else 1.,yes,d.tied>1,bits)
    return results


def statistics_by_arm(tok,qs,records,labels,arm):
    rows=[records[i,arm] for i in range(6)]
    grades=[labels[i,arm] for i in range(6)]
    traits=defaultdict(int)
    collection=defaultdict(lambda:defaultdict(list))
    timing=[]
    for i,(q,r,grade) in enumerate(zip(qs,rows,grades,strict=True)):
        reader=ProsePayload(tok,secret(r['key']))
        text=r['text']
        check(len(reader.local.ids(text))==r['units'],'Wrong canonical count')
        z=quality(text,q)
        z['complete']=z['complete'] and not r['incomplete_utf8']
        for k in ('words','answer','complete','nonempty','copied','repeated'):
            traits[k]+=z[k]
        traits['short']+=int(z['words']<MIN_WORDS)
        traits['in_range']+=int(90<=z['words']<=120)
        trials={}
        for name,value in variants(text,reader.local):
            if name.startswith('forced_') and z['words']:
                check(len(reader.local.ids(value))!=r['units'],'No BPE length change')
            start=time.process_time_ns()
            c=reader.candidates(value)
            out=predictions(c,r)
            if name=='clean':
                timing.append((time.process_time_ns()-start)/1.e6)
            trials[name]=c
            for method,decision in out.items():
                reference=predictions(trials['clean'],r)[method]
                collection[method][name.split('_')[0]].append(
                    (decision,reference,grade if name=='clean' else None))
        check(len(trials)==22 and trials['clean']==trials['typed'],'Different retyped decision')
    usage={k:sum(r[k] for r in rows) for k in ('seconds','sampler','tokens','decisions','forwards','units',
          'raced','aligned','fixed_boundary','grouped','unavailable','capped','filled',
          'tentative','busy','draft_matches','raw_entropy','hidden_entropy')}
    usage.update(ms_per_bpe=usage['seconds']*1.e3/max(usage['tokens'],1),
                 hidden_nats=usage['hidden_entropy']/max(1,usage['unavailable']),
                 mean_nats=usage['raw_entropy']/max(1,usage['decisions']),
                 median_reader_ms=statistics.median(timing))
    traits.update(n=6,strict=sum(x.startswith('22') for x in grades),detailed=grades.count('222'),
                  facts=sum(x[0]=='2' for x in grades),language=sum(x[1]=='2' for x in grades))
    scores={m:{v:outcomes(r,m,rows[0]['bits']) for v,r in g.items()} for m,g in collection.items()}
    return dict(shape=dict(traits),usage=usage,scores=scores)


def gates(data,a):
    base=data['plain']
    report=data[a]
    q,b=report['shape'],report['usage']
    conditions=dict(complete=q['complete']>=5,answer=q['answer']>=5,detailed=q['detailed']>=3,
                    strict=q['strict']>=max(4,base['shape']['strict']-1))
    v=report['scores']['joint']
    clean,edit=v['clean']['0.01'],v['forced']['0.01']
    if a!='plain':
        number=a=='local8'
        conditions.update(clean=clean['correct']>=(2 if number else 3),
                          forced=edit['correct']>=(8 if number else 12),
                          strict_correct=clean['strict_correct']>=(1 if number else 2),
                          no_errors=clean['wrong']==0,few_errors=edit['wrong']<=1)
        if number:
            conditions['raw']=report['scores']['declared']['clean']['raw_exact']>=3
        if a=='draft':
            before=data['local']['scores']['joint']
            conditions.update(more=b['tentative']>=25,observed=b['draft_matches']>=.6*b['tentative'],
                clean_gain=clean['correct']>=before['clean']['0.01']['correct'],
                shift_gain=edit['correct']>=before['forced']['0.01']['correct']+3)
    overhead=b['ms_per_bpe']/base['usage']['ms_per_bpe']-1
    return dict(passed=all(conditions.values()),checks=conditions,overhead=overhead,
                needs_profile=overhead>.15)


def run(tokenizer,data,folder,out,*,grades=None):
    tok,qs,meta,records=load(tokenizer,data,folder)
    if grades is None:
        packet(qs,records,out)
        print('Reconciled 24 rows, six packets prepared')
        return
    labels=ratings(grades)
    results={a:statistics_by_arm(tok,qs,records,labels,a) for a in ARMS}
    for a in ARMS:
        results[a]['gate']=gates(results,a)
    info=dict(metadata=meta,groups=results,sha256=dict(ratings=digest(grades),tokenizer=TOKENIZER,
              generated=digest(folder/'fast.jsonl'),metadata=digest(folder/'run.json')))
    out.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer','data','folder','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--grades',type=Path)
    run(**vars(p.parse_args()))
