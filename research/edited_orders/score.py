"""Fixed protocol for evaluating S26b on edited sentences; no generating model needed."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import binomtest

from wassermark.event_code import extract_bytes,full_plan,shape
from wassermark import event_extra as lex
from wassermark.daylight_reader import CautiousReader
from wassermark.exercise_reader import CompleteExerciseReader as Reader,ExerciseKey
from wassermark.prose_generate import vocabulary
from .blind import write,raw
from .tasks import HERE,ARMS,cases

LEVELS=(.001,.01)


def verdict(hit,row):
    if not row['marked']:
        return "fp" if hit.detected else "quiet"
    if not hit.detected:
        return "miss"
    target=row['data']
    payload=hit.value.to_bytes(hit.bits//8,"big") if hit.value is not None else None
    return "correct" if payload==target else "wrong"


def no_insert(reader,rows,case):
    r,s,f=shape(rows)
    options,_,fee=full_plan(r,s,f)
    if fee>.001:
        return False,None
    hits={(n,slot) for n,e in options for slot,_ in reader._read(rows,n,s,e)}
    if len(hits)!=1:
        return False,None
    _,slot=next(iter(hits))
    data=extract_bytes(slot)
    return True,data


def paired(rows):
    x=sum(r['state']=="correct" and not r['base_correct'] for r in rows)
    y=sum(r['state']!="correct" and r['base_correct'] for r in rows)
    return dict(gain=x,loss=y,p=binomtest(x,x+y).pvalue if x+y else 1.)


def analyze(outputs,tokenizer):
    tok=vocabulary(tokenizer)
    grades={int(i):s for i,s in json.loads((HERE/"ratings.json").read_bytes()).items()}
    assert len(grades)==60
    result=[]
    diffs=[]
    for c in cases():
        joint=Reader(tok,ExerciseKey.demo(c["seed"]))
        r=joint.events
        assert r.encode(c['data'])==c['events'] if c['marked'] else True
        for a,arm in enumerate(ARMS):
            idx=5*c['i']+a
            z=outputs[idx]
            t=z['text']
            obs=lex.extract(t)
            goal=tuple((x,None,u) for x,_,u in c['events']) if arm=='privacy' else c['events']
            if arm=='append':
                goal=goal+(c['new'],)
            first=r.detect(t)
            tic=time.process_time_ns()
            second=r.detect(t,alpha=.01)
            ms=(time.process_time_ns()-tic)/1.e6
            assert first==second
            accepted,data=no_insert(r,obs,c)
            prev=CautiousReader.evaluate(joint,t)
            combined=joint.evaluate(t)
            alllevels={}
            for level in LEVELS:
                old=prev.decide(level)
                new=combined.decide(level)
                alllevels[str(level)]=[verdict(old,c),verdict(new,c)]
                if (old.detected,old.bits,old.value)!=(new.detected,new.bits,new.value):
                    diffs.append(dict(id=idx,alpha=level,before=vars(old),after=vars(new)))
            result.append(dict(id=idx,arm=arm,marked=c['marked'],bits=c['width']*8,
                 state=verdict(first,c),base_hit=accepted,base_correct=c['marked'] and accepted and data==c['data'],
                 base_wrong=c['marked'] and accepted and data!=c['data'],initial=Counter(obs)==Counter(c['events']),
                 goal=Counter(obs)==Counter(goal),added=c['new'] in obs,ms=ms,shape=shape(obs),price=first.p,
                 reason=first.reason,n=first.size,grade=grades.get(idx),joint=alllevels,capped=z['capped']))
    summary={}
    for arm in ARMS:
        sub=[r for r in result if r['arm']==arm and r['marked']]
        controls=[r for r in result if r['arm']==arm and not r['marked']]
        blind=[r for r in sub if r['grade']]
        assert (len(sub),len(controls),len(blind))==(72,18,12)
        counts=Counter(r['state'] for r in sub)
        slices={}
        for bits in range(0,65,8):
            group=[r for r in sub if r['bits']==bits]
            slices[bits]=dict(Counter(r['state'] for r in group))
        averages={key:sum(bool(r[key]) for r in sub) for key in
                  ('base_correct','base_wrong','initial','goal','added','capped')}
        summary[arm]=dict(states=dict(counts),paired=paired(sub),**averages,
                slices=slices,ci=list(binomtest(counts['correct'],len(sub)).proportion_ci()),
                false=sum(r['state']=='fp' for r in controls),base_false=sum(r['base_hit'] for r in controls),
                rubric=[sum(int(r['grade'][j]) for r in blind) for j in range(3)],
                strict=sum(r['grade']=='111' for r in blind),
                joint_quality=sum(r['state']=='correct' and r['grade']=='111' for r in blind),
                combined={str(a):[dict(Counter(r['joint'][str(a)][j] for r in sub+controls)) for j in range(2)]
                          for a in LEVELS},ms=np.percentile([r['ms'] for r in sub],[50,95]).tolist())
        print(arm,counts,averages,summary[arm]['joint_quality'],summary[arm]['false'],summary[arm]['paired'])
    print("R9b/R10c differences",len(diffs))
    return dict(summary=summary,route_differences=diffs,records=result)


if __name__=="__main__":
    if len(sys.argv)==3:
        run,outputs,_=raw(Path(sys.argv[2]))
        write(HERE/"run.json",json.dumps(run,indent=2)+"\n")
        write(HERE/"outputs.jsonl","".join(json.dumps(outputs[i],ensure_ascii=False)+"\n" for i in range(450)))
    outputs={r["id"]:r for r in map(json.loads,(HERE/"outputs.jsonl").read_bytes().splitlines())}
    assert sorted(outputs)==list(range(450))
    y=analyze(outputs,Path(sys.argv[1]))
    (HERE/"results.json").write_text(json.dumps(y,indent=2,allow_nan=False)+"\n")
