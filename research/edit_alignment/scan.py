"""One fixed cutoff per detector including its own search cost."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from wassermark.exp_scan import detect
from wassermark.prose_token import ProseToken
from wassermark.projected_race import ProjectedRace


def summarize(rows, alpha):
    report={}
    for name in ('ar','ar4','all'):
        stats={}
        for action in ['clean','typed','sub','del','ins','edited']:
            take=[r for r in rows if (name=='all' or name==r['model']) and
                  (r['edit']==action or action=='edited' and r['edit'] in ['sub','del','ins'])]
            base=np.array([r['old_guess']==r['bit'] and r['p_abs']<=alpha for r in take])
            new=np.array([r['guess']==r['bit'] and r['p']<=alpha for r in take])
            original=np.array([r['clean_correct'] and r['clean_p']<=alpha for r in take])
            bad=original & ~base
            stats[action]=dict(n=len(take),before=int(base.sum()),after=int(new.sum()),
              false=int(sum(r['guess']!=r['bit'] and r['p']<=alpha for r in take)),
              naive=int(sum(r['naive_guess']==r['bit'] and r['p_naive']<=alpha for r in take)),
              originally_marked=int(original.sum()),lost=int(bad.sum()),rescued=int((bad&new).sum()),
              new_lost=int((base&~new).sum()),median_ms=float(np.median([r['ms'] for r in take])))
        report[name]=stats
    return report


def run(models, inputs, out):
    tok=ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    races={}
    records=[]
    bases={}
    for line in inputs.read_text().splitlines():
        r=json.loads(line)
        if r['scheme']!='absolute':
            continue
        key = r['key']
        if key not in races:
            races[key]=ProjectedRace(tok,np.random.default_rng([8,key]).bytes(32))
        race = races[key]
        start=time.process_time()
        d=detect(race,r['text'],presence=r['bit'] is None)
        seconds=time.process_time()-start
        old=race.detect(r['text'])
        assert abs(old['p']-d.p_abs)<1.e-12
        if r['edit']=='clean':
            bases[r['group']]=d,old
        b,c=bases[r['group']]
        if r['edit']=='typed':
            assert b==d
        records.append(dict(id=r['id'],model=r['group'].split('-')[0],edit=r['edit'].split('_')[0],bit=r['bit'],
            old_guess=old['guess'],clean_correct=c['guess']==r['bit'],clean_p=b.p_abs,ms=round(1000*seconds,5),**asdict(d)))
    summary={str(alpha):summarize(records,alpha) for alpha in (.01,.001)}
    for k,item in summary['0.01'].items():
        for label in ('clean','sub','del','ins','edited'):
            row=item[label]
            print(k,label,*[row[f] for f in ('n','before','after','naive','lost','rescued','new_lost')],round(row['median_ms'],3))
    out.write_text(json.dumps(dict(metrics=summary,records=records),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['models','inputs','out']:
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
