"""In-memory bench for the two Fast schedules on an *already loaded* network.

The caller supplies stable prompts, a policy factory, and the original scalar
function. No weights, network, storage or accidental service callbacks here.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import torch

from .batch import batched_fast
from wassermark.qwen25 import PAD


class Observed:
    def __init__(self, base):
        self.base = base
        self.n = 0
        self.steps = []

    def forward_done(self, device):
        self.n += 1
        self.base.forward_done(device)

    def draw(self, scores, pos, prefix):
        token = int(self.base.draw(scores,pos,prefix))
        self.steps.append((self.n,pos,all(t<PAD for t in prefix),token))
        return token


@dataclass
class Outcome:
    ids: list[list[int]]
    steps: list[list[tuple[int,int,bool,int]]]
    summary: dict


def _sync(devices):
    for device in devices:
        torch.cuda.synchronize(device)


def run_pass(net, prompts, factory, scalar, limit, width, devices=()):
    if not prompts or width<1:
        raise ValueError('set a positive batch width and nonempty prompts')
    _sync(devices)
    t = time.perf_counter()
    policies = [Observed(factory(i)) for i in range(len(prompts))]
    if len({id(p.base) for p in policies}) != len(prompts):
        raise ValueError('factory reused a policy')
    _sync(devices)
    setup = time.perf_counter()-t
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    physical = 0
    outputs = []
    t = time.perf_counter()
    for lo in range(0,len(prompts),width):
        if width==1:
            outputs.append(scalar(net,prompts[lo],policies[lo],limit))
            physical += policies[lo].n
        else:
            group = batched_fast(net,prompts[lo:lo+width],policies[lo:lo+width],limit)
            physical += group.physical_forwards
            outputs.extend(group.ids)
    _sync(devices)
    seconds = time.perf_counter()-t
    tokens = sum(map(len,outputs))
    peaks = {str(d):torch.cuda.max_memory_allocated(d) for d in devices}
    summary = dict(width=width,setup_s=setup,seconds=seconds,visible=tokens,
                   tokens_s=tokens/seconds if seconds else None,physical=physical,
                   active=sum(p.n for p in policies),decisions=sum(len(p.steps) for p in policies),
                   peak_allocated_bytes=peaks)
    return Outcome(outputs,[p.steps for p in policies],summary)


def compare_rows(first, second):
    if not (len(first.ids)==len(second.ids)==len(first.steps)==len(second.steps)):
        raise ValueError('unpaired benchmark')
    rows = []
    for i,(l,r,a,b) in enumerate(zip(first.ids,second.ids,first.steps,second.steps,strict=True)):
        mismatch = next((j for j,(u,v) in enumerate(zip(a,b)) if u!=v),None)
        if mismatch is None:
            reason = None if len(a)==len(b) else 'length'
            if reason:
                mismatch = min(len(a),len(b))
        else:
            reason = next(k for k,u,v in zip(('forward','slot','open','token'),a[mismatch],b[mismatch])
                          if u!=v)
        rows.append(dict(index=i,identical_ids=l==r,identical_trace=a==b,
                         first_step=mismatch,first_field=reason))
    return dict(n=len(rows),same_ids=sum(r['identical_ids'] for r in rows),
                same_trace=sum(r['identical_trace'] for r in rows),rows=rows)


def compare_fast(net,prompts,factory,scalar,limit,*,width=4,devices=()):
    """Two orders, with a separate 8-token warm-up for each implementation.

    Return aggregate timing and paired diagnostics plus full in-memory runs,
    for blind inspection if the two implementations diverge. Never choose the
    faster pass or substitute the visible text of one mode for the other.
    """
    if width<=1 or len(prompts)<width:
        raise ValueError('need one complete multi-row batch')
    if torch.device(net.device).type=='cuda' and not devices:
        raise ValueError('provide all CUDA devices used for this model')
    for size in (1,width):
        run_pass(net,prompts[:width],factory,scalar,min(limit,8),size,devices)
    runs = [run_pass(net,prompts,factory,scalar,limit,size,devices)
            for size in (1,width,width,1)]
    measures = [r.summary for r in runs]
    summary = dict(timing=measures,pairs=[compare_rows(runs[0],runs[1]),compare_rows(runs[3],runs[2])],
                   reproducible=[compare_rows(runs[0],runs[3]),compare_rows(runs[1],runs[2])],
                   time_ratio=(measures[0]['seconds']+measures[3]['seconds'])/
                              (measures[1]['seconds']+measures[2]['seconds']))
    return summary,runs
