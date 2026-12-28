"""Combine frozen held-out caches by identity, not by tuned threshold."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wassermark.evaluation import holm_adjust
from .analysis import contrast,summary_blocks
from .design import digest
from .heldout import load_scores,publish_csv
from .subset import N,SEED,HALF,indices


def merge(cache,other,keep=None):
    """Refuse collisions, re-ordered shapes or non-finite rows."""
    for name,methods in other.items():
        seen=cache.setdefault(name,{})
        if set(seen)&set(methods):
            raise ValueError('colliding names')
        size=next(iter(seen.values())).shape if seen else None
        for method,rows in methods.items():
            a=rows if keep is None else rows[keep]
            if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all() or size not in (None,a.shape):
                raise ValueError('misaligned rows')
            size=a.shape
            seen[method]=a


def joined(paths,lang,checksum):
    name=f'{lang}-{N}-{SEED}.npz'
    full=load_scores(paths['assignment']/name)
    total=len(full['en']['W_dp'])
    ix=indices(total)
    combined={}
    merge(combined,full,ix)
    merge(combined,load_scores(paths['fractional']/name),ix)
    metadata={}
    expected=dict(lang=lang,n=N,seed=SEED,full_lists=total,per_half=HALF,
                  indices_sha256=digest(ix),embeddings_sha256=checksum)
    for label in ('subset','external'):
        file=paths[label]/name
        record=json.loads(file.with_suffix('.json').read_text())
        if not all(record[k]==v for k,v in expected.items()):
            raise ValueError(f'wrong input or row order for {label}')
        merge(combined,load_scores(file))
        metadata[label]=record
    if not all(len(a)==HALF*2 for group in combined.values() for a in group.values()):
        raise ValueError('incorrect number of pairs')
    return combined,metadata


def external_report(pairs):
    """Only W against SemField blocks on the two preset endpoints is gated."""
    if set(pairs)!={'rus','qqp'}:
        raise ValueError('both splits required')
    rows=[]
    for lang in ('rus','qqp'):
        methods=pairs[lang]['trans_delete']
        item=contrast(methods['W_dp'],methods['semfield_blocks3'])
        rows.append(dict(language=lang,**item))
    adjusted=holm_adjust([x['mcnemar']['p'] for x in rows])
    for r,p in zip(rows,adjusted,strict=True):
        delta=r['tpr_difference']
        r['holm_p']=float(p)
        r['passed']=bool(delta['delta']>=.1-1.e-14 and delta['lo']>0 and
                         p<.05 and abs(r['fpr_delta'])<=.005+1.e-14)
    return dict(first='W_dp',second='semfield_blocks3',scenario='trans_delete',
                n=N,seed=SEED,alpha=.01,comparisons=rows)


def subset_report(scores):
    """Secondary nominal 1% rules for unknown length and conditional evidence."""
    def tpr(s,m):
        from .analysis import decisions
        return float(decisions(scores[s][m],.01)[1][:,1].mean())
    c=contrast(scores['trans_delete']['W_cond'],scores['trans_delete']['W_dp'])
    h7=dict(trans=tpr('trans','H7_X'),trans_delete=tpr('trans_delete','H7_X'))
    return dict(alpha=.01,conditional=c,conditional_pass=c['tpr_difference']['delta']>=-.05-1.e-14,
                H7_X=h7,path_pass=h7['trans']>=.65 and h7['trans_delete']>=.25)


def diagnostics(full,continuous):
    results={}
    for prefix in ('W','M'):
        s=full['trans_delete']
        vs_diag=contrast(s[prefix+'_linear'],s[prefix+'_diag'])
        vs_dp=contrast(s[prefix+'_linear'],s[prefix+'_dp'])
        results[prefix+'_linear']=dict(vs_diag=vs_diag,vs_dp=vs_dp,
            useful=vs_diag['tpr_difference']['delta']>=.1-1.e-14 and abs(vs_diag['fpr_delta'])<=.005+1.e-14,
            within_five_points=vs_dp['tpr_difference']['delta']>=-.05-1.e-14)
    related={}
    for scenario in ('trans_delete','trans_swap'):
        a=continuous[scenario]['U_linear6']
        rows={}
        for m in ('M_dp','W_dp','raw_rank','raw_trend'):
            c=contrast(a,full[scenario][m])
            c['within_margin']=c['tpr_difference']['delta']>=-.05-1.e-14 and abs(c['fpr_delta'])<=.005+1.e-14
            rows[m]=c
        related[scenario]=rows
    return dict(linear=results,U_linear6=related)


def run(assignment,fractional,subset,external,control_results,continuous_results,out,languages):
    out.mkdir(parents=True,exist_ok=True)
    data={}
    for lang in languages:
        def checksum(base):
            v=base/lang/'vectors.sha256'
            if v.is_file():
                return v.read_text().split()[0]
            # The primary Russian run is able to finish before all lengths.
            return json.loads((base/lang/'confirm.json').read_text())['embeddings_sha256']
        sig=checksum(control_results)
        if sig!=checksum(continuous_results):
            raise ValueError('mismatched embeddings')
        paths=dict(assignment=assignment,fractional=fractional,subset=subset,external=external)
        table,meta=joined(paths,lang,sig)
        data[lang]=table
        publish_csv(out/f'{lang}.csv',summary_blocks(table,lang,N,SEED,secondary=False))
        small={s:{m:v for m,v in group.items() if m in ('H7_X','simple_refit','W_cond','R_cond')}
               for s,group in table.items()}
        publish_csv(out/f'{lang}-secondary.csv',summary_blocks(small,lang,N,SEED))
        info=dict(subset=subset_report(table),metadata=meta)
        if lang=='rus':
            name=f'{lang}-{N}-{SEED}.npz'
            info['full']=diagnostics(load_scores(assignment/name),load_scores(fractional/name))
        (out/f'{lang}.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    if set(data)=={'rus','qqp'}:
        (out/'external.json').write_text(json.dumps(external_report(data),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('assignment','fractional','subset','external','control_results','continuous_results','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--languages',nargs='+',choices=['rus','qqp'],default=['rus','qqp'])
    run(**vars(p.parse_args()))
