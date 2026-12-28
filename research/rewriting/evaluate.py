"""Outcomes of R1, including unchanged and semantically imperfect rewrites."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from wassermark.wordcode import words
from research.word_payload.pilot import reader

KINDS=('clean','middle','para','forward','roundtrip')


def distance(a,b):
    if len(a)>len(b):
        return distance(b,a)
    prev=list(range(len(a)+1))
    for j,w in enumerate(b,1):
        curr=[j]
        for i,v in enumerate(a,1):
            curr.append(min(prev[i]+1,curr[-1]+1,prev[i-1]+int(w!=v)))
        prev=curr
    return prev[-1]


def line(row,kind):
    return row['original'] if kind=='clean' else ' '.join(row[kind])


def control(rows, encoder, lang):
    texts=list(dict.fromkeys(t for row in rows for k in ('sentences','para','forward','roundtrip')
                              for t in row[k]))
    matrix=encoder.encode(texts,batch_size=24)
    assert np.isfinite(matrix).all()
    lookup=dict(zip(texts,matrix,strict=True))
    details=[]
    for row in rows:
        record={}
        ref=words(row['original'])
        assert ref==words(' '.join(row['sentences']))
        for kind in KINDS[1:]:
            text=line(row,kind)
            new=words(text)
            values=[a @ b for a,b in zip(map(lookup.__getitem__,row['sentences']),
                      map(lookup.__getitem__,row[kind]),strict=True)]
            tokens=set(re.findall(r'[0-9]+',text))
            record[kind]=dict(changed=ref!=new,edit=distance(ref,new)/max(1,len(ref)),
                    cosine=float(np.mean(values)),low_cosine=float(np.min(values)),
                    numbers=int({'450','650'}<=tokens) if lang=='ru' else None)
        details.append(record)
    return details


def stats(subset,lang):
    out={}
    for k in KINDS[1:]:
        data=[r[k] for r in subset]
        summary=out[k]=dict(n=len(data),changed=sum(t['changed'] for t in data),
                   mean_distance=float(np.mean([t['edit'] for t in data])),
                   mean_cosine=float(np.mean([t['cosine'] for t in data])),
                   median_worst_sentence=float(np.median([t['low_cosine'] for t in data])))
        if lang=='ru':
            summary['numbers']=sum(t['numbers'] for t in data)
    return out


def evaluate_ru(rows):
    reports={}
    for alpha in (.01,.001):
        z=reports[str(alpha)]={kind:Counter() for kind in KINDS}
        observed=0
        for row in rows:
            a,seed,bits,v=row['name'].split('-')
            if float(a)!=alpha:
                continue
            observed+=1
            r=reader(alpha,int(seed))
            for kind in KINDS:
                finding=r.decode(line(row,kind))
                outcome='silent' if not finding.detected else 'right' if (
                       str(finding.bits)==bits and str(finding.value)==v) else 'wrong'
                z[kind][outcome]+=1
        assert z['clean']['right']==observed and observed
        print(alpha, {k:dict(v) for k,v in z.items()},flush=True)
    return reports


def evaluate_en(rows, models):
    from research.paired_prose.quality import Paired, LABELS
    from wassermark.prose_token import ProseToken
    s=Paired(ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok)
    scores={}
    for item in rows:
        family,arm,item_id=item['name'].split('-')
        key=(family,arm,item_id)
        if key in scores:
            raise ValueError('duplicate answer')
        scores[key]={k:s.evaluate(line(item,k),arm)[0] for k in KINDS}
    out={}
    for family in ('ar','fast'):
        out[family]={}
        for alpha in (.01,.001):
            z=out[family][str(alpha)]={}
            for test,source in LABELS.items():
                dest=z[test]={}
                for kind in KINDS:
                    group=dest[kind]={}
                    for arm,tag in [(source,'marked'),('plain','plain')]:
                        group_scores=[v for (f,a,i),v in scores.items() if f==family and a==arm]
                        assert len(group_scores)==12
                        after=[s[kind][test]<=alpha for s in group_scores]
                        clean=[s['clean'][test]<=alpha for s in group_scores]
                        group[tag]=dict(n=len(after),hits=int(sum(after)),
                            retained=int(sum(x and y for x,y in zip(after,clean))))
                if alpha==.01:
                    print(family,test,*[dest[k]['marked']['hits'] for k in KINDS],flush=True)
    return out


def run(folder,models,out):
    import torch
    from wassermark.encoders import MiniEncoder
    torch.set_num_threads(1)
    meta=json.loads((folder/'run.json').read_bytes())
    raw=(folder/'results.json').read_bytes()
    rows=json.loads(raw)
    lang=meta['lang']
    assert len(rows)==meta['documents']==dict(ru=50,en=192)[lang]
    details=control(rows,MiniEncoder(models/'minilm'),lang)
    control_info=stats(details,lang)
    if lang=='ru':
        result=evaluate_ru(rows)
    else:
        for family in ('ar','fast'):
            control_info[family]=stats([d for r,d in zip(rows,details,strict=True)
                                        if r['name'].startswith(family+'-')],lang)
        result=evaluate_en(rows,models.parent/'qwen')
    report=dict(meta=meta,sha256=hashlib.sha256(raw).hexdigest(),
                transformations=control_info,detection=result)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','models','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
