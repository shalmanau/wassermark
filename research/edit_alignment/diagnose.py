"""Diagnostic upper reference for a detector given the changed word's location."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
import numpy as np
from scipy.special import gammaincc
from wassermark.prose_token import ProseToken
from wassermark.projected_race import ProjectedRace
from wassermark.wordcode import lexical_text


def oracle(race, text, base, where, action):
    """Known alignment only. Score no original token whose value is missing."""
    parts, old = lexical_text(text).split(),lexical_text(base).split()
    ids = race.ids(text)
    if action in ('clean','typed'):
        return race.detect(text)
    prefix = race.ids(' '.join(parts[:where]))
    # The first word is tokenized differently without a preceding space.
    pad = int(where == 0 and action in ('del','ins'))
    before = len(race.ids(' '.join(old[:where+int(action!='ins')+pad])))
    after = len(race.ids(' '.join(parts[:where+int(action!='del')+pad])))
    head = len(prefix)
    assert ids[:head] == race.ids(base)[:head] and ids[after:]==race.ids(base)[before:]
    rows = (list(enumerate(ids[:head])) + list(enumerate(ids[after:],before)))
    u = [race.uniform(j,t) for j,t in rows]
    s0 = -math.fsum(math.log(t) for t in u)
    s1 = -math.fsum(math.log1p(-t) for t in u)
    p = min(1.,2*float(gammaincc(len(u),max(s0,s1))))
    return dict(p=p,guess=int(s1>s0),units=len(u),s0=s0,s1=s1)


def group_name(group):
    return group.split('-')[0]


def show(records):
    for k in sorted({group_name(r['group']) for r in records}):
        rows = [r for r in records if group_name(r['group'])==k]
        for action in ['clean','typed','sub','del','ins']:
            take = [r for r in rows if r['action']==action]
            if not take:
                continue
            for cut in [.01,.001]:
                valid = [r for r in take if r['base_correct'] and r['base_p']<=cut]
                s=[r for r in valid if r['delta']!=0]
                def hits(data,proc=''):
                    return sum(r[proc+'correct'] and r[proc+'p']<=cut for r in data)
                if cut==.01:
                    print(k,action,'ok',hits(take),'/',len(take),'aligned',hits(take,'oracle_'),
                          'retained',hits(valid),'/',len(valid),'shift',hits(s),'/',len(s))


def diagnose(models,inputs,out):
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
        action = r['edit'].split('_')[0]
        if action=='clean':
            bases[r['group']]=r['text']
        base=bases[r['group']]
        d,b = race.detect(r['text']),race.detect(base)
        o=oracle(race,r['text'],base,r['position'],action)
        if action=='typed':
            assert d==b
        row=dict(group=r['group'],id=r['id'],action=action,delta=d['units']-b['units'])
        for metric,prefix in [(d,''),(b,'base_'),(o,'oracle_')]:
            row[prefix+'p']=metric['p']
            row[prefix+'correct']=metric['guess']==r['bit']
        records.append(row)
    show(records)
    out.write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['models','inputs','out']:
        p.add_argument(name,type=Path)
    diagnose(**vars(p.parse_args()))
