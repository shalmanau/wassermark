"""Diagnostic after rejection. True-label threshold loss before comparing alternatives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from research.local_reliability.score import event_data, truth, tail
from . import parity_screen as ps
from . import parity


def describe(rows):
    n = sum(r['n'] for r in rows)
    out = {'texts':len(rows),'events':n,'by_mask':{}}
    for mask in (0,8,16):
        data = [r[mask] for r in rows]
        d = {k:sum(r[k] for r in data)/n for k in ('full_bits','coarse_bits','conditional_bits')}
        d.update(pass_beta=sum(r['residual_p'] <= .001 for r in data),
                 detectable=sum(r['presence'] <= .01 for r in data),
                 both=sum(r['presence'] <= .01 and r['residual_p'] <= .001 for r in data),
                 median_log10=float(np.median([-np.log10(r['residual_p']) for r in data])))
        out['by_mask'][str(mask)] = d
    return out


def evaluate(row,reader,tables,density):
    bits = row['bits']
    _,ev = event_data(reader,row['text'])
    sample = ev[bits]
    y = truth(sample.signs,sample.labels,row['payload'])
    g = sample.kind
    full = float(np.log2(density[g,y]).sum())
    score = int(np.asarray(tables)[g,y].sum())
    cost = 3*(1 << bits)
    joint = min(1.,cost*tail(tables,sample.sizes,score))
    out = {'n':len(y),'bits':bits}
    for mask in (0,8,16):
        if not mask:
            residual_p,presence,coarse = joint,joint,0.
        else:
            c = parity.PARITY[mask-1]
            head = np.stack([density[:,c==v].mean(axis=1) for v in (0,1)],axis=1)
            coarse = float(np.log2(head[g,c[y]]).sum())
            dist = ps.conditional(y,g,mask,tables)
            residual_p = min(1.,cost*float(dist[score]))
            head_tables = ps.coarse_table(mask)
            coarse_p = tail(head_tables,sample.sizes,int(np.asarray(head_tables)[g,y].sum()))
            presence = min(1.,2.*min(coarse_p,joint))
        out[mask] = dict(full_bits=full,coarse_bits=coarse,conditional_bits=full-coarse,
                         presence=presence,residual_p=residual_p)
    return out


def run(root,tok,data,out):
    _,_,large,sha = ps.check_large(tok,data,root/'qwen7-prose-v1/qwen7')
    rows = [r for r in large.values() if r['arm'] in ('local8','local16')]
    if len(rows) != 24:
        raise ValueError('incomplete controls')
    tokenizer = ps.load(tok)
    readers = {k:ps.ProsePayload(tokenizer,ps.secret(k)) for k in ps.KEYS}
    tables = ps.profiles()['by_word']
    d = parity.density(np.array(json.loads(parity.TRAIN.read_bytes())['counts']))
    all_rows = [evaluate(r,readers[r['key']],tables,d) for r in rows]
    report = dict(digests=sha,total=describe(all_rows),
                  by_bits={b:describe([r for r in all_rows if r['bits']==b]) for b in (8,16)})
    print(json.dumps(report['total'],indent=2))
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','tok','data','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
