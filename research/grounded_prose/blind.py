"""Reconcile the R3 notebook and produce the six blinded R2Q packets."""
import argparse
import json
from pathlib import Path
import numpy as np

from research.joint_payload.negative import load
from .generate import requests, digest, DATA, ARMS, MODELS, initial


def read(path):
    return [json.loads(v) for v in path.read_text().splitlines()]


def check(flag,desc):
    if not flag:
        raise ValueError(desc)


def records(tok,data,folder):
    jobs=requests(data)
    meta=json.loads((folder/'run.json').read_bytes())
    check((meta['experiment'],meta['data'],meta['temp'],meta['top'],meta['limit'],
           meta['subblock'],meta['threshold'])==('R3',DATA,.75,64,384,8,.90),'protocol changed')
    tokenizer=load(tok)
    counts,rows={},{}
    for family in MODELS:
        trail=folder/(family+'.jsonl')
        batch=read(trail)
        info=meta['models'][family]
        check(info['n']==len(batch)==30 and info['forwards']==sum(r['forwards'] for r in batch),
              'telemetry mismatch')
        check(max(x['allocated'] for x in info['cleared'])<2**30,'failed to release model')
        counts[family]=digest(trail)
        for i,(job,r) in enumerate(zip(jobs,batch,strict=True)):
            check(all(r[k]==v for k,v in job.items() if k not in ('system','prompt')),'arm mismatch')
            ids=r['ids']
            txt=tokenizer.decode(ids).strip()
            check(r['text']==txt.rstrip('\ufffd') and r['model']==family and r['tokens']==len(ids)
                  and r['capped']==(len(ids)==384) and r['prompt_tokens']==len(initial(tokenizer,job))
                  and r['tokens']<=r['decisions']<=384,'answer mismatch')
            rows[family,r['arm'],i//5]=r
    check(len(rows)==60,'incomplete')
    return read(data),rows,counts,meta


def permutations():
    rng=np.random.default_rng(67223)
    keys=[(m,a) for m in ('ar','fast') for a in ARMS]
    for i in range(6):
        yield [(*keys[j],i) for j in rng.permutation(10)]


def ratings(path):
    grades=[s.split() for s in path.read_text().splitlines() if s.strip()]
    if len(grades)!=6 or any(len(row)!=10 or any(len(v)!=3 or set(v)-set('012') for v in row)
                            for row in grades):
        raise ValueError('six groups of ten grades required')
    return {k:g for keys,group in zip(permutations(),grades,strict=True)
            for k,g in zip(keys,group,strict=True)}


def run(tok,data,folder,output):
    sources,answers,_,_=records(tok,data,folder)
    output.mkdir(exist_ok=True,parents=True)
    for i,(q,keys) in enumerate(zip(sources,permutations(),strict=True)):
        lines=[f"{i+1} {q['prompt']} / {q['answer']}",q['support']]
        lines.extend(str(j)+' '+' '.join(answers[k]['text'].split()) for j,k in enumerate(keys,1))
        (output/f'{i+1:02}.txt').write_text('\n'.join(lines)+'\n')
    print('60 masked samples, 6 independent questions')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('tok','data','folder','output'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
