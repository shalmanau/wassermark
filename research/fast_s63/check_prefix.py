"""S63-C integration test and timing on the frozen top-64 inputs only."""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import statistics
import time

import numpy as np
from research.trace_s49.audit import verify_rows
from .archive import SOURCE, check_text, digest, jobs, lexical_mass, load_tokenizer
from .guard import Slot, Policy
from .prefix import PrefixGuard

HERE=Path(__file__).parent


def candidate(group,guard):
    for j in range(1,len(group)):
        prev,slot=group[j-1:j+1]
        left=prev.token if slot.slot==prev.slot+1 else None
        if guard.stop(left,slot.options,slot.prob,len(group)-j):
            return j
    return len(group)


def oracle(group,guard):
    slots=[Slot(s.slot,lexical_mass(s,guard.label),guard.label(s.options[0]),
                0.,s.ready,guard.label(s.token)) for s in group]
    t=[guard.price*(len(group)-j) for j in range(len(group))]
    target=Policy(limits=t,prefix=True)
    for j in range(1,len(group)):
        if not target.keep(slots,j,slots[j-1].actual,False):
            return j
    return len(group)


def profile(root,model):
    tok=load_tokenizer(model)
    guard=PrefixGuard(tok)
    old=json.loads((HERE/'guard.json').read_bytes())
    summary={}
    for name,path,tag in (('fast7','paired/profile','paired'),('fast15','fastcpu','fastcpu')):
        files=json.loads((SOURCE/f"audit_{tag}.json").read_bytes())['files']
        series=root/path/'fast.jsonl'
        if digest(series)!=files[series.name]:
            raise ValueError("wrong original")
        count=Counter()
        cases=[]
        for job,item in zip(jobs(),map(json.loads,series.read_bytes().splitlines()),strict=True):
            check_text(tok,item,job)
            file=root/path/item['file']
            if digest(file)!=files[file.name]:
                raise ValueError("wrong trace")
            with np.load(file,allow_pickle=False) as data:
                steps=verify_rows(data,item)
            for f,members in itertools.groupby(steps,key=lambda s:s.forward):
                slots=list(members)
                if f==steps[-1].forward:
                    count['last_groups']+=1
                    count['last_multiple']+=int(len(slots)>1)
                    for j in range(1,len(slots)):
                        curr,prev=slots[j],slots[j-1]
                        if curr.slot!=prev.slot+1:
                            continue
                        too_late=guard.stop(prev.token,curr.options,curr.prob,len(slots)-j)
                        max_remaining=min(8-(curr.slot+item['prompt_tokens'])%8,320-curr.slot)
                        for r in range(len(slots)-j,max_remaining+1):
                            count['last_ambiguous']+=int(guard.stop(prev.token,curr.options,curr.prob,r)!=too_late)
                        count['last_if_min']+=int(too_late)
                    continue
                if len(slots)<2:
                    continue
                j=candidate(slots,guard)
                if j!=oracle(slots,guard):
                    raise AssertionError("different decision")
                count['groups']+=1
                count['checks']+=min(j,len(slots)-1)
                count['postponed']+=len(slots)-j
                count['affected']+=int(j!=len(slots))
                cases.append(slots)
        baseline=old[name]
        if (count['postponed']!=baseline['policies']['0.01']['tail_price']['observed_delayed']
            or count['groups']!=baseline['overview']['studied_calls']):
            raise AssertionError("wrong series")
        # No model call or synchronization is simulated. Same prepared top-64
        # rows and warm token cache, repeated without resampling any decision.
        elapsed=[]
        for cycle in range(31):
            started=time.process_time_ns()
            held=sum(len(slots)-candidate(slots,guard) for slots in cases)
            elapsed_ns=time.process_time_ns()-started
            if held!=count['postponed']:
                raise AssertionError("non-deterministic")
            if cycle:
                elapsed.append(elapsed_ns)
        summary[name]=dict(counts=dict(count),repetitions=len(elapsed),
                           median_cpu_ms=statistics.median(elapsed)/1.e6,
                           median_us_per_test=statistics.median(elapsed)/count['checks']/1.e3)
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('s49',type=Path)
    cli.add_argument('model',type=Path)
    cli.add_argument('--out',type=Path,default=HERE/'prefix.json')
    args=cli.parse_args()
    result=profile(args.s49,args.model)
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(result)
