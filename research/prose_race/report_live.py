"""Recompute the original P8a reader, blind quality audit and timing summaries."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import numpy as np

from wassermark.projected_race import ProjectedRace
from wassermark.prose_token import ProseToken
from wassermark.wordcode import lexical_text


def run(models,folder,out,ratings=None):
    rows=[json.loads(p.read_bytes()) for p in sorted(folder.glob('ar-2027-*.json'))]
    prompts=json.loads(Path(__file__).with_name('prompts.json').read_text())
    assert len(rows)==36 and len(prompts)==12
    order=np.random.default_rng(126809).permutation(len(rows))
    if ratings is None:
        audit=[dict(id=j+1,prompt=prompts[rows[i]['question']],answer=rows[i]['text']) for j,i in enumerate(order)]
        out.write_text(json.dumps(audit,ensure_ascii=False))
        return
    grades=json.loads(ratings.read_text())
    assert len(grades)==len(rows)
    tok=ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    race=ProjectedRace(tok,np.random.default_rng([8,2027]).bytes(32))
    for j,i in enumerate(order):
        row=rows[i]
        grade=grades[j]
        assert grade['id']==j+1
        assert type(grade['major_factual_error'])==type(grade['language_damage'])==bool
        row['audit']=grade
        t=row.pop('text')
        assert hashlib.sha256(t.encode()).hexdigest()==row['sha256']
        assert row['detector']==race.detect(t)==race.detect(lexical_text(t).upper().replace(' ','   '))
    groups={}
    for mode in ('plain','raw','marked'):
        sub=[r for r in rows if r['generator']['mode']==mode]
        assert sorted(r['question'] for r in sub)==list(range(12))
        d=[r['detector'] for r in sub]
        g=[r['generator'] for r in sub]
        summary=groups[mode]=dict(seen=len(sub),median_words=median(x['count'] for x in d),
                 direction=sum(x['guess']==m['bit'] for x,m in zip(d,g,strict=True)),
                 median_seconds=median(x['seconds'] for x in g),races=sum(x['races'] for x in g),
                 matches=sum(x['matching'] for x in g),tokens=sum(x['tokens'] for x in g),
                 ms_token=1000*sum(x['seconds'] for x in g)/sum(x['tokens'] for x in g),
                 sampler_ms_token=1000*sum(x['sampler'] for x in g)/sum(x['tokens'] for x in g),
                 errors=sum(r['audit']['major_factual_error'] for r in sub),
                 damaged=sum(r['audit']['language_damage'] for r in sub))
        for a in (.01,.004,.001):
            summary[str(a)]=dict(found=sum(x['p']<=a for x in d),
                      correct=sum(x['guess']==m['bit'] and x['p']<=a for x,m in zip(d,g,strict=True)))
        print(mode,summary)
    out.write_text(json.dumps(dict(groups=groups,items=rows,
          audit_sha256=hashlib.sha256(ratings.read_bytes()).hexdigest()),indent=2,
          allow_nan=False,ensure_ascii=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['models','folder','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--ratings',type=Path)
    run(**vars(p.parse_args()))
