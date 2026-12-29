"""Model-free schedule reconstruction for Fast fixed subblocks and batched calls."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from research.trace_s49.steps import steps


HERE = Path(__file__).parent
LAYOUT = ('s49_fastcpu','s49_paired','s60_paired')
BLOCK = 32
SUB = 8


def stage(offset, slot):
    """Stage 0 = full prompt prefill. Each new block has a finalize, then 4 subblocks."""
    b, rem = divmod(offset+slot,BLOCK)
    return 5*b+(0 if rem==0 else 1+rem//SUB)


def bounds(item):
    if item['prompt_tokens'] < BLOCK:
        raise ValueError('require at least one full prompt block per row')
    offset = item['prompt_tokens'] % BLOCK
    # The first available position of any active forward cannot follow an end.
    # An end sampled earlier under a mask does not cause a new forward on its own.
    n = item['tokens'] + int(not item['capped'])
    if n<1:
        raise ValueError('no generation or stop')
    upper = Counter(stage(offset,i) for i in range(n))
    if offset:
        upper[0] = 1
    lower = {k:1 for k in upper}
    f = item['forwards']
    assert len(lower) <= f <= sum(upper.values())
    spare, missing = f-len(lower),sum(upper.values())-f
    return ({k:max(1,v-missing) for k,v in upper.items()},
            {k:min(v,1+spare) for k,v in upper.items()})


def exact_trace(item, trace):
    offset = item['prompt_tokens'] % BLOCK
    att = {1:0}
    for st in trace:
        step = stage(offset,st.slot)
        if att.setdefault(st.forward,step) != step:
            raise ValueError('one forward crossed a synchronous stage')
    if set(att) != set(range(1,item['forwards']+1)):
        raise ValueError('unaccounted forward in trace')
    if list(att.values()) != sorted(att.values()):
        raise ValueError('out-of-order stage')
    return Counter(att.values())


def record(item,trace=None):
    lo,hi = bounds(item)
    exact = exact_trace(item,trace) if trace is not None else None
    if exact is not None:
        assert set(exact)==set(lo)==set(hi)
        assert all(lo[k]<=v<=hi[k] for k,v in exact.items())
    return dict(lo=lo,hi=hi,exact=exact,f=item['forwards'])


def together(group):
    def sum_max(field):
        stages = set.union(*(set(r[field]) for r in group))
        return sum(max(r[field].get(k,0) for r in group) for k in stages)
    serial = sum(r['f'] for r in group)
    lower = max(max(r['f'] for r in group),sum_max('lo'))
    upper = min(serial,sum_max('hi'))
    assert lower <= upper
    if len(group)==1:
        assert lower==upper==serial
    out = {'min':lower,'max':upper}
    if all(r['exact'] is not None for r in group):
        out['exact'] = sum_max('exact')
        assert lower<=out['exact']<=upper
    return out


def packed(records, width):
    fields = Counter()
    for i in range(0,len(records),width):
        group = records[i:i+width]
        for kind,n in together(group).items():
            fields[kind+'_calls']+=n
            fields[kind+'_rows']+=len(group)*n
    total = sum(v['f'] for v in records)
    key = 'exact' if 'exact_calls' in fields else 'max'
    return {**fields,'call_ratio':total/fields[key+'_calls'],
            'row_ratio':fields[key+'_rows']/total}


def timings(items):
    def total(k):
        return sum(v[k] for v in items)
    time = total('seconds' if 'seconds' in items[0] else 'seconds_including_trace')
    r = dict(n=len(items),seconds=time,forwards=total('forwards'),tokens=total('tokens'),
             decisions=total('decisions'),tokens_s=total('tokens')/time,
             ms_per_forward=time*1000/total('forwards'))
    if 'sampler_s' in items[0]:
        r.update(sampler_s=total('sampler_s'),race_s=total('race_s'))
    return r


def archive(label):
    src,profile = label.split('_')
    if src=='s49':
        root = HERE.parent/'trace_s49'
        folder = root/'evidence'/profile
        manifest = json.loads((root/f'audit_{profile}.json').read_bytes())['files']
    else:
        root = HERE.parent/'grounded_s60'
        folder = root/'evidence'/profile/'profile'
        manifest = json.loads((root/'audit_paired_gate.json').read_bytes())
    for name,val in manifest.items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != val:
            raise ValueError('archived material changed')
    items = list(map(json.loads,(folder/'fast.jsonl').read_text().splitlines()))
    assert len(items) == (12 if src=='s49' else 16)
    records = []
    for item in items:
        if src=='s49':
            with np.load(folder/item['file'],allow_pickle=False) as data:
                row = record(item,steps(data,item,include_tail=True))
        else:
            row = record(item)
        records.append(row)
    groups = {'all':timings(items)}
    if src=='s60':
        for name in ('plain','pivot'):
            groups[name] = timings([item for item in items if item['arm']==name])
    out = dict(sha256=manifest['fast.jsonl'],timings=groups,
               batches={str(w):packed(records,w) for w in (1,2,4,8)})
    return out


if __name__ == '__main__':
    data = {stage:archive(stage) for stage in LAYOUT}
    ratios = [data[stage]['batches']['4'] for stage in LAYOUT[1:]]
    data['prototype'] = all(r['call_ratio']>=1.6 and r['row_ratio']<=2.5 for r in ratios)
    (HERE/'batch_cost.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(data['prototype'])
    for k in LAYOUT:
        print(k,data[k]['timings'])
        for width,stats in data[k]['batches'].items():
            print(width,stats)
