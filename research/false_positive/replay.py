"""Regression on the positive development outputs of B1 and L4."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from research.false_positive.profiles import construct, profiles
from wassermark.local_race import LocalRace
from wassermark.projected_race import ProjectedRace
from wassermark.prose_token import ProseToken


def simulate(tok, scheme, bit, key):
    joint=construct(tok,key)
    material=np.random.default_rng([8,key]).bytes(32)
    if scheme=='absolute':
        field='absolute' if bit is None else 'binary'
        setattr(joint,field,ProjectedRace(tok,material))
    elif scheme=='local':
        field='local' if bit is None else 'local_binary'
        setattr(joint,field,LocalRace(tok,material))
    else:
        raise ValueError(scheme)
    return joint


def summarize(rows,method,alpha):
    clean={}
    counts=Counter()
    for r,v in rows:
        item=v[method]
        hit=item.p<=alpha and item.number==r['bit']
        if r['edit']=='clean':
            counts['n']+=1
            counts['original']+=hit
            old=v['old']
            old_hit=old.p<=alpha and old.number==r['bit']
            counts['original_lost_vs_old']+=old_hit and not hit
            counts['original_added_vs_old']+=hit and not old_hit
            clean[r['group']]=(hit,item)
        elif r['edit']=='typed':
            assert item==clean[r['group']][1]
            counts['identical_retyping']+=1
        else:
            before=clean[r['group']][0]
            counts['edits']+=1
            counts['detected']+=hit
            counts['retained']+=hit and before
            counts['new']+=hit and not before
            counts['lost']+=not hit and before
            counts['wrong']+=item.p<=alpha and item.number!=r['bit']
            counts[r['edit'].split('_')[0]]+=hit
            old=v['old']
            old_hit=old.p<=alpha and old.number==r['bit']
            counts['gained_vs_old']+=hit and not old_hit
            counts['lost_vs_old']+=old_hit and not hit
    return dict(counts)


def run(models,source,output):
    tok=ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    cache, groups={}, {'absolute':[], 'local':[]}
    for line in source.read_text().splitlines():
        r=json.loads(line)
        key=r['scheme'],r['bit'] is not None,r['key']
        if key not in cache:
            cache[key]=simulate(tok,r['scheme'],r['bit'],r['key'])
        j=cache[key]
        items,_,_=j.assess(r['text'],controls=True)
        scores=profiles(items)
        x=scores['primary']
        check=j.detect(r['text'])
        assert check['detected']==(x.p<=.01)
        assert not check['detected'] or (check['p'],check['number'])==(x.p,x.number)
        groups[r['scheme']].append((r,scores))
    assert list(map(len,groups.values()))==[16*17,8*17]
    results={}
    for scheme,rows in groups.items():
        results[scheme]={}
        for a in [.01,.001]:
            results[scheme][str(a)]={m:summarize(rows,m,a) for m in ['primary','old','archive','no_scan']}
            for m in ['old','primary']:
                data=results[scheme][str(a)][m]
                print(scheme,a,m,*(data[k] for k in ('original','detected','retained','lost','new','wrong')))
    output.write_text(json.dumps(dict(input=hashlib.sha256(source.read_bytes()).hexdigest(),
                                     results=results),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['models','source','output']:
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
