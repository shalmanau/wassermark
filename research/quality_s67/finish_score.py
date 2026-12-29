"""Reproduce full S55 decisions, then test pre-registered S67-B prefixes once each."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from tokenizers import Tokenizer

from research.live_trial_s55.generate import secret
from research.live_trial_s55.workload import KEYS
from research.trace_s49.audit import require
from research.word_pivots.controls import HALF, calibrated
from wassermark.lexical_pivot import Lexicon, Reader
from wassermark.wordcode import words, lexical_text

from .finish import options
from .finish_blind import HERE, SOURCE, READERS, STAGES, assignments, shared, source, tag

LEVELS=(.01,.001)
RULES=('C','F','L','E','R','CF','LER','CFLER')


def quality(marks):
    require(len(marks)==2 and all(len(m)==5 and set(m)<={'0','1'} for m in marks),'two votes')
    common=''.join('1' if a==b=='1' else '0' for a,b in zip(*marks,strict=True))
    return common,{k:all(common['CFLER'.index(c)]=='1' for c in k) for k in RULES}


def transition(base,variant):
    require(base.keys()==variant.keys(), 'pair mismatch')
    gained=[i for i in base if variant[i] and not base[i]]
    lost=[i for i in base if base[i] and not variant[i]]
    n=len(gained)+len(lost)
    p=min(1.,2.*sum(math.comb(n,i) for i in range(1+min(len(gained),len(lost))))/(1<<n))
    return dict(gained=gained,lost=lost,agree_yes=sum(base.values())-len(lost),
                agree_no=len(base)-sum(base.values())-len(gained),p=p)


def references():
    refs={}
    for lang in ('ru','en'):
        with np.load(HERE.parent/'word_pivots'/(lang+'_controls.npz'),allow_pickle=False) as data:
            for i,key in enumerate(KEYS[lang]):
                refs[lang,key]=[x[:HALF[lang],1,i] for x in data.values()]
    return refs


def inspect(text,reader,reference):
    certificate=reader.certify(text)
    require(certificate.clean==reader.detect(text)==reader.detect(lexical_text(text)),'retype')
    raw={'clean':certificate.clean,'worst':certificate.worst}
    fixed={k:float(calibrated(v,reference)) for k,v in raw.items()}
    return dict(certificate=asdict(certificate),values=raw,calibrated=fixed)


def evaluate(tok):
    lex=Lexicon(tok)
    refs=references()
    rows=source()
    full,unique=shared(rows)
    votes=json.loads((HERE/'finish_votes.json').read_bytes())
    for name,ids in assignments(unique).items():
        require(set(votes[name]['rows'])==set(ids),'unrecognized set of ballots')
    prior={}
    originals={}
    for model,stage in STAGES:
        profile=f'{model}_{stage}'
        prior[profile]=json.loads((SOURCE/f'quality_{profile}.json').read_bytes())
        originals[profile]=json.loads((SOURCE/f'scores_{profile}.json').read_bytes())
    audited=[]
    for row in rows:
        item=row['task']
        profile=row['profile']
        stem=row['index']
        prompt=item['prompt']
        text=row['row']['text']
        key=item['key']
        reader=Reader(lex,secret(key),mode='H')
        checkpoints=[asdict(x)|{'score':x.score} for x in options(prompt,text)]
        entry=dict(profile=profile,model=row['model'],index=stem,id=item['id'],arm=item['arm'],
                   endpoints=checkpoints,versions={})
        for method,s in row['group'].items():
            address=tag(prompt,s)
            require(text.startswith(s),'not a prefix')
            if address in full:
                src,idx=full[address]
                grades=[prior[src][i]['rows'][idx]['marks'] for i in ('1','2')]
            else:
                grades=[votes[name]['rows'][address]['marks'] for name in READERS
                        if address in votes[name]['rows']]
            common,accepted=quality(grades)
            result=inspect(s,reader,refs[item['lang'],key])
            if method=='full':
                original=originals[profile][stem]['measures']['pivot']
                require(original['certificate']==result['certificate'],'original certificate')
                for kind in ('values','calibrated'):
                    for metric,v in result[kind].items():
                        require(original[kind][metric]==v,'original p-value')
            entry['versions'][method]=dict(changed=text!=s,old=address in full,sha256=address,
                chars=len(s),words=len(words(s)),grades=grades,joint=common,quality=accepted,**result)
        audited.append(entry)
    return audited


def binary(v,main='calibrated',alpha=.01):
    flags=dict(v['quality'])
    flags.update({k:v[main][k]<=alpha for k in ('clean','worst')})
    for k in ('clean','worst'):
        for rule in ('CF','CFLER'):
            flags[k+'_'+rule]=flags[k] and flags[rule]
    return flags


def count(records,kind,alpha):
    flags=[binary(r,kind,alpha) for r in records]
    return {f:sum(v[f] for v in flags) for f in flags[0]}


def gate(base,three,finish,n):
    return bool(finish['CF']>=base['CF']+(2 if n==12 else 1)
        and finish['CF']>=three['CF'] and finish['C']>=base['C']
        and finish['clean_CFLER']>max(base['clean_CFLER'],three['clean_CFLER'])
        and finish['clean']+1>=base['clean'] and finish['worst']+1>=base['worst'])


def summarize(rows):
    report={}
    for model,expected in [('ar4',12),('fast',4)]:
        for arm in ('pivot','plain'):
            bundle={x['id']:x['versions'] for x in rows if x['model']==model and x['arm']==arm}
            require(len(bundle)==expected, 'wrong number of topics')
            stats={}
            for method in next(iter(bundle.values())):
                order=[v[method] for v in bundle.values()]
                report_counts={kind:{f'{a:g}':count(order,kind,a) for a in LEVELS}
                               for kind in ('values','calibrated')}
                stats[method]=dict(changed=sum(r['changed'] for r in order),
                    words=sum(r['words'] for r in order),median=median(r['words'] for r in order),
                    **report_counts)
            deltas={}
            for prior in ('full','three') if arm=='pivot' else ('full',):
                x={i:binary(row[prior]) for i,row in bundle.items()}
                y={i:binary(row['finish']) for i,row in bundle.items()}
                deltas[prior]={field:transition({i:v[field] for i,v in x.items()},
                                                {i:v[field] for i,v in y.items()})
                               for field in next(iter(x.values()))}
            entry=dict(summary=stats,deltas=deltas)
            if arm=='pivot':
                entry['gate']=gate(*(stats[p]['calibrated']['0.01']
                                     for p in ('full','three','finish')),n=expected)
            report[model+'/'+arm]=entry
    unique={v['sha256']:v for r in rows for v in r['versions'].values() if not v['old']}
    agreement=Counter()
    for v in unique.values():
        u,w=v['grades']
        agreement['all']+=int(u==w)
        agreement['strict']+=int((u=='11111')==(w=='11111'))
        for i,k in enumerate('CFLER'):
            agreement[k]+=int(u[i]==w[i])
    return dict(unique=len(unique),agreement=dict(agreement),panels=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tokenizer',type=Path)
    p.add_argument('--dest',type=Path,default=HERE)
    args=p.parse_args()
    records=evaluate(Tokenizer.from_file(str(args.tokenizer)))
    final=summarize(records)
    for name,data in [('finish_rows.json',records),('finish_summary.json',final)]:
        (args.dest/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,
                                     sort_keys=True,indent=2)+'\n')
    print(final['unique'],final['agreement'])
    for name,panel in final['panels'].items():
        print(name,panel.get('gate','-'))
        for method,r in panel['summary'].items():
            print(method,r['changed'],r['words'],r['calibrated']['0.01'])
