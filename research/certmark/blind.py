"""Reconcile GPU controls and issue the eight-answer R2Q packets without labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from research.certmark import generate as g
from research.grounded_prose import blind as r3
from research.joint_payload.negative import load
from research.qwen7.split import SOURCES

ORDER = [(f,a) for f in ('ar','fast') for a in g.ARMS]


def permutations(*,two_bytes=False):
    rng = np.random.default_rng(81771 if two_bytes else 55643)
    order = [k for k in ORDER if not two_bytes or k[1].endswith('16')]
    return [[(*order[j],i) for j in rng.permutation(len(order)).tolist()] for i in range(6)]


def ratings(path,*,two_bytes=False):
    groups = [line.split() for line in path.read_text().splitlines() if line.strip()]
    size = 4 if two_bytes else 8
    if len(groups) != 6 or any(len(row)!=size or any(len(x)!=3 or set(x)-set('012') for x in row)
                               for row in groups):
        raise ValueError(f'expected six groups of {size} R2Q grades')
    return {k:x for ks,row in zip(permutations(two_bytes=two_bytes),groups,strict=True)
            for k,x in zip(ks,row,strict=True)}


def verify(family,trial,tokenizer,q):
    check = r3.check
    check(all(trial[k]==v for k,v in q.items() if k not in ('system','prompt')),'assignment')
    ids = trial['ids']
    raw = tokenizer.decode(ids).strip()
    plain = raw.rstrip('\ufffd')
    tokens = len(ids)
    n = trial['decisions']
    check(trial['text']==plain and trial['model']==family and trial['tokens']==tokens
          and trial['capped']==(tokens==384) and 0<tokens<=n<=384 and bool(plain)
          and trial['prompt_tokens']==len(g.r3.initial(tokenizer,q))
          and trial['incomplete_utf8']==(plain!=raw) and '\ufffd' not in plain,'display')
    check(0 <= trial['aligned'] <= trial['raced'] <= n and trial['forwards']>0
          and trial['seconds'] >= trial['sampler'] >= 0.,'timing or assignments')
    keys = ('raced','repeated','skipped','off_prefix')
    check(all(trial[k]>=0 for k in keys) and sum(trial[k] for k in keys)==n,'decision accounting')
    if trial['channel']=='raw':
        check(0<=trial['aligned_native']<=trial['raced'] and trial['skipped']==trial['single']==0,
              'invalid original support')
    else:
        check(trial['aligned_native'] is None,'unexpected native scoring')
    if family=='ar':
        check(trial['off_prefix']==0,'hole in AR generation')


def records(tok,data,folder,*,two_bytes=False):
    jobs = g.split_requests(data) if two_bytes else g.requests(data)
    experiment = 'CertMark2x8-R3' if two_bytes else 'CertMark-R3'
    arms = [a for a in g.ARMS if not two_bytes or a.endswith('16')]
    meta = json.loads((folder/'run.json').read_bytes())
    check = r3.check
    check((meta['experiment'],meta['data'],meta['temp'],meta['top'],meta['limit'],
           meta['subblock'],meta['threshold'],meta['author_sha256'])==
          (experiment,g.r3.DATA,.75,64,384,8,.90,g.check_source()),'protocol')
    tokenizer = load(tok)
    rows,sums = {},{'run':g.r3.digest(folder/'run.json')}
    check(meta['counts']==dict.fromkeys(arms,6),'arm counts')
    expected = [(len(g.r3.initial(tokenizer,j))+384+31)//32*32 for j in jobs]
    for family,name in g.r3.MODELS.items():
        path = folder/(family+'.jsonl')
        batch = r3.read(path)
        spec = meta['models'][family]
        check(spec['n']==len(batch)==6*len(arms) and spec['forwards']==sum(r['forwards'] for r in batch),
              'telemetry')
        check(spec['family']==family and spec['name']==name and spec['revision']==SOURCES[name]['revision']
              and spec['tensors']==339 and spec['weights']==[7773383680,7457849344]
              and spec['widths']==expected and spec['cache']==dict(n=28,length=33 if family=='ar' else 32)
              and len(spec['devices'])==len(spec['cleared'])==2,'model configuration')
        check(max(x['allocated'] for x in spec['cleared'])<=2**30,'release')
        sums[family] = g.r3.digest(path)
        for i,(job,r) in enumerate(zip(jobs,batch,strict=True)):
            verify(family,r,tokenizer,job)
            check(('chunk_bits' in r)==two_bytes,'unexpected chunking')
            rows[family,r['arm'],i//len(arms)] = r
    check(len(rows)==12*len(arms),'incomplete sample')
    return r3.read(data),rows,sums,meta


def packet(sources,rows,out,*,two_bytes=False,check_only=False):
    out.mkdir(exist_ok=True,parents=True)
    for i,(q,keys) in enumerate(zip(sources,permutations(two_bytes=two_bytes),strict=True)):
        lines = [f"{i+1} {q['prompt']} / {q['answer']}",q['support']]
        lines.extend(str(j)+' '+' '.join(rows[k]['text'].split()) for j,k in enumerate(keys,1))
        target = out/f'{i+1:02}.txt'
        rendered = '\n'.join(lines)+'\n'
        if check_only:
            r3.check(target.read_text()==rendered,'changed blind packet')
        else:
            target.write_text(rendered)


def run(tok,data,folder,out,*,two_bytes=False):
    questions,rows,_,_ = records(tok,data,folder,two_bytes=two_bytes)
    packet(questions,rows,out,two_bytes=two_bytes)
    print(len(rows),'masked trials, six questions')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tok','data','folder','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--two-bytes',action='store_true')
    run(**vars(p.parse_args()))
