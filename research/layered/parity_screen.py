"""S14c. One common linear function on the frozen R2-7 symbol tapes."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.joint_payload.negative import ALPHAS, load
from research.local_reliability.negative import profiles
from research.local_reliability.score import event_data, truth, tail
from research.qwen7.records import load as check_large
from research.walsh_clock.r2s import KEYS, secret
from wassermark.prose_payload import ProsePayload
from . import core, parity, screen

HERE = Path(__file__).parent
SELECTED = 8


def reduce_rows(matrix, mask):
    """Use four rows as independent coordinates of the kernel of the form."""
    parity.check(mask)
    out = matrix.copy()
    pivot = mask.bit_length()-1
    out[:,pivot] = 0
    for i in range(pivot):
        if (mask>>i)&1:
            out[:,pivot] ^= matrix[:,i]
    return out


@lru_cache(maxsize=32)
def coarse_table(mask):
    parity.check(mask)
    hist = np.array(json.loads(parity.TRAIN.read_bytes())['counts'])
    return tuple(parity.averaged_weights(f,mask) for f in parity.density(hist))


def conditional(symbols,kind,mask,tables):
    """Permute the 32 row scores by parity. Every bucket contains exactly 16."""
    parity.check(mask)
    bit = parity.PARITY[mask-1]
    order = np.argsort(bit,kind='stable')
    arranged = tuple(tuple(t[j] for j in order) for t in tables)
    sizes = core.conditional_counts(bit[symbols]<<4,kind,1)
    return core.conditional_law(arranged,sizes,1)


def evaluate(z,matrix,kind,mask,tables):
    if mask == 0:
        return core.evaluate(z,matrix,kind,0,tables)
    if not np.array_equal(matrix,reduce_rows(matrix,mask)):
        raise ValueError('the parity is not shared')
    sizes = tuple(map(int,np.bincount(kind,minlength=2)))
    full = core.grouped_scores(z,matrix,kind,tables)
    choices = []
    for b,v in full.items():
        best = int(v.argmax())
        score = int(v[best])
        cost = 3*len(v)
        val = cost*tail(tables,sizes,score)
        choices.append((val,b,best if b else None,int(np.count_nonzero(v==score)),score,cost))
    choices.sort()
    joint,width,value,ties,score,cost = choices[0]
    unique = ties == 1 and joint < choices[1][0]
    head = coarse_table(mask)
    coarse = tail(head,sizes,int(np.asarray(head)[kind,z].sum()))
    dist = conditional(z,kind,mask,tables)
    if score >= len(dist):
        raise ArithmeticError('impossible conditional score')
    residual = cost*float(dist[score])
    return core.Decision(min(1.,2.*min(coarse,joint)),coarse,min(1.,joint),
                         min(1.,residual),width,value,unique)


def status(d,bits,value,alpha):
    if d.presence_p > alpha:
        return 'absent'
    if d.payload_p > min(alpha,.001) or not d.unique:
        return 'partial'
    return 'right' if (d.width,d.value) == (bits,value) else 'wrong'


def add(target,label):
    target['n'] += 1
    target[label] += 1
    target['found'] += int(label != 'absent')
    target['wrong'] += 0
    target['right'] += 0


def summarize(rows, readers, tables):
    stats = {}
    detail = {}
    transitions = {}
    t0 = time.process_time()
    for i,r in enumerate(rows):
        b,v = r['bits'],r['payload']
        code = core.identifier(b,v)
        reader = readers[r['key']]
        group = r['model']+str(b)
        for action,text in screen.views(r,reader):
            _,events = event_data(reader,text)
            sample = events[b]
            syms = truth(sample.signs,sample.labels,v)
            cells = reader.classes.histogram(text)
            if len(cells) != len(syms):
                raise ValueError('address length')
            for seed in screen.SIM_SEEDS:
                base = core.labels(cells,seed,r['key'])
                outcomes = {}
                for mask in (0,SELECTED):
                    mat = reduce_rows(base,mask) if mask else base
                    origin = core.translate(syms,mat,code)
                    decision = evaluate(origin,mat,sample.kind,mask,tables)
                    for alpha in ALPHAS:
                        key = str(alpha)
                        label = status(decision,b,v,alpha)
                        branch = str(mask)
                        dst = stats.setdefault(key,{}).setdefault(branch,{})
                        add(dst.setdefault(action,Counter()),label)
                        if action in ('clean','forced','p128'):
                            dst = detail.setdefault(key,{}).setdefault(branch,{}).setdefault(group,{})
                            add(dst.setdefault(action,Counter()),label)
                        outcomes[mask,key] = label
                for alpha in ALPHAS:
                    key = str(alpha)
                    pair = outcomes[0,key]+'-'+outcomes[SELECTED,key]
                    transitions.setdefault(key,{}).setdefault(action,Counter())[pair] += 1
        if i%4 == 3:
            print(i+1,round(time.process_time()-t0,2),'CPU seconds',flush=True)
    ref,z = stats['0.01']['0'],stats['0.01'][str(SELECTED)]
    reps = len(screen.SIM_SEEDS)
    def delta(k,metric):
        return (z[k][metric]-ref[k][metric])/reps
    checks = dict(original=delta('clean','found')>=4 and delta('clean','right')>=-3 and
                  delta('clean','wrong')<=0,
                  prefix=delta('p128','found')>=4 and delta('p128','right')>=-1 and
                  z['clean']['right']>=.75*ref['clean']['right'] and delta('p128','wrong')<=0 and
                  delta('clean','wrong')<=0)
    return dict(results=stats,by_arm=detail,paired=transitions,criteria=checks,gate=any(checks.values()),
                cpu_seconds=time.process_time()-t0)


def run(root,tok,data,out):
    choice = json.loads((HERE/'parity_choice.json').read_text())
    if not choice['eligible'] or choice['selected'] != SELECTED:
        raise ValueError('different selected parity')
    if hashlib.sha256(parity.TRAIN.read_bytes()).hexdigest() != choice['train_sha256']:
        raise ValueError('changed training inputs')
    _,_,large,sha = check_large(tok,data,root/'qwen7-prose-v1/qwen7')
    rows = [r for r in large.values() if r['arm'] in ('local8','local16')]
    if len(rows) != 24:
        raise ValueError('wrong set')
    tokenizer = load(tok)
    readers = {k:ProsePayload(tokenizer,secret(k)) for k in KEYS}
    report = summarize(rows,readers,profiles()['by_word'])
    report.update(digests=sha,seeds=screen.SIM_SEEDS,mask=SELECTED,maximum_beta=.001)
    prior = json.loads((HERE/'screen.json').read_text())
    for alpha,results in report['results'].items():
        for name,c in results['0'].items():
            if c['found'] != prior['results'][alpha]['0'][name]['found']:
                raise AssertionError('control detection differs')
            if alpha == '0.001' and c['right'] != prior['results'][alpha]['0'][name].get('right',0):
                raise AssertionError('control recovery differs')
    for mask,by_view in report['results']['0.01'].items():
        print(mask,[(name,d['n'],d['found'],d['right'],d['wrong']) for name,d in by_view.items()])
    print(report['criteria'])
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','tok','data','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
