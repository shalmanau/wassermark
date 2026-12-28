"""D4c. Conditional three-branch decisions and structural transfer to the R4 reader."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import math
import time

import numpy as np
from scipy.stats import binomtest

from research.gfusion import audit, scoring
from research.walsh_clock.r2s import secret
from wassermark.prose_payload import ProsePayload, select

HERE = Path(__file__).parent


def classify(results,arm,expected,alpha):
    d = select(results,alpha=alpha)
    if not d.detected:
        return 'refusal'
    if arm == 'plain':
        return 'false'
    if d.bits != (0 if arm == 'local' else 8):
        return 'wrong_width'
    return 'exact' if d.value == expected else 'wrong_number'


def project(row,tok,qwen):
    ready,seen = set(),set()
    for e in row['events']:
        j = e['position']
        if j<row['length'] and all(i in seen for i in range(j)):
            ready.add(j)
        seen.add(j)
    if len(ready) != row['ready']:
        raise ValueError('visibility mismatch')
    return {name:audit.projection(row['ids'],tok,dst,ready)
            for name,dst in [('native',tok),('qwen',qwen)]}


def ratio(counts):
    def value(c):
        return c['matched']/math.sqrt(c['total'])
    return value(counts['qwen'])/value(counts['native'])


def summarize(rows,ratings,tok,qwen):
    group,overall = {},{'native':Counter(),'qwen':Counter()}
    for arm in scoring.ARMS:
        joint,projection = {},{'native':Counter(),'qwen':Counter()}
        for i in range(6):
            row = rows[i,arm]
            reader = ProsePayload(tok,secret(row['key']))
            for name,counts in project(row,tok,qwen).items():
                projection[name].update(counts)
                overall[name].update(counts)
            correct = ratings[i,arm]=='1111'
            for tag,text in scoring.variants(row['text'],reader.local):
                view = tag.split('_')[0]
                candidates = reader.candidates(text)
                if view == 'clean':
                    original = candidates
                if view == 'typed' and candidates != original:
                    raise AssertionError('retyping mismatch')
                for alpha in scoring.LEVELS:
                    c = joint.setdefault(str(alpha),{}).setdefault(view,Counter())
                    label = classify(candidates,arm,row['payload'],alpha)
                    start = classify(original,arm,row['payload'],alpha)
                    c.update({'n':1,label:1,'strict_exact':int(label=='exact' and correct),
                              'started':int(start=='exact'),
                              'retained':int(start==label=='exact')})
        group[arm] = dict(joint=joint,projection=projection,ratio=ratio(projection))
    p = ratio(overall)
    clean = [group[a]['joint']['0.01']['clean'] for a in ('local','local8')]
    checks = dict(transfer=p>=.70, local=clean[0]['exact']>=3,local8=clean[1]['exact']>=2,
                  no_wrong=not any(s['wrong_width']+s['wrong_number'] for s in clean))
    return dict(groups=group,total=overall,ratio=p,checks=checks,gate=all(checks.values()))


def probe(folder,tok_path,qwen_path,ratings_path,out):
    expected = json.loads((HERE/'marked_result.json').read_text())
    if (expected['run_sha256'] != scoring.digest(folder/'run.json') or
            expected['ratings_sha256'] != scoring.digest(ratings_path)):
        raise ValueError('changed experiment')
    _,tok,_,rows = scoring.load(folder,tok_path)
    qwen = audit.checked(qwen_path,audit.QWEN)
    stats = summarize(rows,scoring.ratings(ratings_path),tok,qwen)
    stats.update(run=expected['run_sha256'],ratings=expected['ratings_sha256'])
    for a,d in stats['groups'].items():
        print(a,d['joint']['0.01']['clean'],d['joint']['0.01']['forced'],round(d['ratio'],3))
    print('overall',stats['total'],stats['ratio'],stats['checks'],stats['gate'])
    out.write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


def negative(corpus,tok_path,out,*,native=True,keys=scoring.KEYS):
    manifest = json.loads((HERE.parent/'false_positive/data.json').read_text())
    if scoring.digest(corpus) != manifest['data_sha256']:
        raise ValueError('different B6 records')
    tok = audit.checked(tok_path,audit.SOURCES['files']['tokenizer.json'] if native else audit.QWEN)
    records = [json.loads(v) for v in corpus.read_text().splitlines()]
    if len(records) != 6000:
        raise ValueError('incomplete HC3')
    results = dict(corpus=manifest['data_sha256'],vocabulary=scoring.digest(tok_path),groups=[])
    for key in keys:
        reader = ProsePayload(tok,secret(key))
        for group in ('ru-human','ru-chat'):
            tic = time.process_time()
            hits = {str(a):Counter() for a in scoring.LEVELS}
            for r in records:
                candidates = reader.candidates(r[group])
                for a in scoring.LEVELS:
                    z = select(candidates,alpha=a)
                    if z.detected:
                        hits[str(a)][str(z.bits)] += 1
            by_level = {}
            n = len(records)
            for a in scoring.LEVELS:
                counts = hits[str(a)]
                k = counts.total()
                p = binomtest(k,n,p=a,alternative='greater').pvalue
                ci = binomtest(k,n,p=a).proportion_ci(confidence_level=.95,method='exact')
                by_level[str(a)] = dict(hits=k,breakdown=counts,fraction=k/n,ci95=[ci.low,ci.high],
                                        p_gt=float(p),flag=bool(p<=.05/12))
            data = dict(key=key,group=group,n=n,levels=by_level,cpu_s=time.process_time()-tic)
            print(key,group,[x['hits'] for x in by_level.values()],round(data['cpu_s'],1),flush=True)
            results['groups'].append(data)
            out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest='action',required=True)
    for name,args in [('probe',('folder','tok_path','qwen_path','ratings_path','out')),
                      ('negative',('corpus','tok_path','out'))]:
        parser = modes.add_parser(name)
        for arg in args:
            parser.add_argument(arg,type=Path)
    params = vars(p.parse_args())
    {'probe':probe,'negative':negative}[params.pop('action')](**params)
