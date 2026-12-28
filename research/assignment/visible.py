"""Audit the discrepancy between numerical vectors and visible C1 answers."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np

from .generated import N,SEEDS,ALPHAS,FAMILIES,all_scores,read_views,c1_sources,sha
from .analysis import null_p
from .design import attacks
from .batch import SKIP


def quality(rows):
    repeats=[]
    for row in rows:
        seq=row['completion_ids']
        triples=list(zip(seq,seq[1:],seq[2:]))
        repeats.append(1-len(set(triples))/len(triples))
    return dict(count=len(rows),empty=sum(not r['completion'].strip() for r in rows),
                mean_repeat3=float(np.mean(repeats)),any_repeat3=int(np.count_nonzero(repeats)),
                median_visible_chars=float(np.median([len(r['completion'].strip()) for r in rows])))


def audit(raw,prompts,previous,dest):
    record=dict(source_digest=c1_sources(prompts,raw),models={})
    with (previous/'metrics.csv').open() as fp:
        expected={(r['model'],r['scenario'],r['method'],int(r['seed']),float(r['alpha'])):
                  (int(r['tp']),int(r['fp'])) for r in csv.DictReader(fp)
                  if r['view']=='completion'}
    measures=[]
    plans=attacks('cgt',N,10)
    for model in FAMILIES['c1']:
        file=raw/f'{model}.jsonl'
        rows=[json.loads(line) for line in file.read_text().splitlines()]
        chosen=rows[::4]
        views=read_views(raw/(model+'-completion.npz'),10,4)
        visible=np.asarray([bool(r['completion'].strip()) for r in chosen]).reshape(-1,N).all(1)
        translations={l:json.loads((raw/f'{model}-completion-{l}.json').read_text())[::4] for l in ('de','ru')}
        empty={l:sum(not item.strip() for item in texts) for l,texts in translations.items()}
        cosines={l:np.sum(views['en']*views[l],axis=2) for l in ('de','ru')}
        record['models'][model]=dict(source_file_sha256=sha(file),all_draws=quality(rows),first_draw=quality(chosen),
           accepted=int(visible.sum()),refused_1based=(np.flatnonzero(~visible)+1).tolist(),empty_mt=empty,
           median_cosine={k:float(np.median(v)) for k,v in cosines.items()})
        for seed in SEEDS:
            for lang in ('de','ru'):
                scores=all_scores(views['en'],views[lang],seed,plans,labels=('en',lang))
                for scenario,methods in scores.items():
                    if lang=='ru' and scenario.startswith('en'):
                        continue
                    m=9 if scenario.endswith('_delete') else 12
                    for method,x in methods.items():
                        _,p=null_p(method,x,m,N)
                        for alpha in ALPHAS:
                            negative,positive=(p<=alpha).T
                            tp,fp=int(positive.sum()),int(negative.sum())
                            if (tp,fp)!=expected[(model,scenario,method,seed,alpha)]:
                                raise AssertionError('original result changed')
                            ok=visible&(x[:,1]!=SKIP)
                            measures.append(dict(model=model,scenario=scenario,method=method,seed=seed,
                                  alpha=alpha,n=10,fp=fp,tp_numeric=tp,tp_visible=int((positive&ok).sum()),
                                  refused=int((~ok).sum())))
    if len(measures)!=len(expected):
        raise AssertionError('coverage mismatch')
    record['checked']=len(measures)
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'quality.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    with (dest/'visible.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=measures[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(measures)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','prompts','previous','dest'):
        p.add_argument(name,type=Path)
    audit(**vars(p.parse_args()))
