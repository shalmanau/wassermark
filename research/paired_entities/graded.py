"""S17-G. Verify grades and prescribed relations before opening test outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time
import numpy as np
from scipy.stats import binomtest

from wassermark import entities as e
from wassermark.joint_reader import JointKey,JointReader
from wassermark.prose_generate import vocabulary
from .blind import load,ratings
from .workload import TASKS,KEYS,MODELS,ARMS,parameters

LEVELS=(.001,.01)


def audit(text,events):
    """Auto-accept only two ordered triples, each present once, either order."""
    lookup=e._lookup()
    observed=[x for w in re.findall(r"[^\W\d_]+",e.normalize(text)) for x in lookup.get(w,())]
    a,b=(list(enumerate(event)) for event in events)
    return observed in (a+b,b+a)


def prepare(root,models,grades,out):
    labels=ratings(grades)
    rows,run=load(root,models)
    records=[]
    check={}
    for (i,m,a),r in sorted(rows.items()):
        rid=f"{i+1:02}/{m}/{a}"
        seed,v,events,plain=parameters(i)
        target=events if a=="entities" else plain
        auto=a=="free" or audit(r["text"],target)
        if not auto:
            check[rid]=dict(expected=e.terms(target),answer=r['text'])
        records.append(dict(r,grade=labels[i,m,a],id=rid,auto=auto))
    for m in MODELS:
        assert sum(r['forwards'] for r in records if r['model']==m)==run["models"][m]['forwards']
    out.mkdir(exist_ok=True,parents=True)
    (out/"answers.json").write_text(json.dumps(dict(records=records,run=run),ensure_ascii=False,indent=2)+"\n")
    (out/"review.json").write_text(json.dumps(check,ensure_ascii=False,indent=2)+"\n")
    print(len(labels),"ratings",len(check),"manual inspections")


def score(r,reader,manual):
    a=r['arm']
    _,value,_,_=parameters(r['source'])
    facts=r['auto'] or manual[r['id']][0]
    quality=facts and r['grade']=="1111"
    text=r['text']
    start=time.process_time_ns()
    full=reader.evaluate(text)
    elapsed=(time.process_time_ns()-start)/1e6
    observations=e.extract(text)
    require_all=e.Reader(reader.entities.key,method='Full')
    tests={}
    for level in LEVELS:
        single=reader.entities.from_sets(observations,alpha=level)
        strict=require_all.from_sets(observations,alpha=level)
        for name,hit in [('R6',full.decide(level)),('S17',single),('Full',strict),('S5',full.prose)]:
            marked=a in (("local16","entities") if name=="R6" else ("local16",) if name=="S5" else ("entities",))
            found=hit.p<=level if name=="S5" else hit.detected
            right=found and (hit.bits,hit.value)==(16,value)
            status=("false" if found else "tn") if not marked else (
                     "correct" if right else "wrong" if found else "refused")
            tests[f"{name}/{level}"]=dict(result=status,p=hit.p,bits=hit.bits if found else None,
                                            value=hit.value if found else None,reason=getattr(hit,'reason',None))
    return dict(model=r['model'],arm=a,id=r["id"],i=r["source"],label=r["grade"],facts=facts,
                quality=quality,sizes=list(map(len,observations)),cpu_ms=elapsed,tests=tests)


def aggregate(profile,details):
    summaries=[]
    comparisons=[]
    for m in MODELS:
        passed={}
        for a in ARMS:
            records=[r for r in profile['records'] if r['model']==m and r['arm']==a]
            rows=sorted((r for r in details if r['model']==m and r['arm']==a),key=lambda r:r["i"])
            assert len(records)==len(rows)==len(TASKS)
            tests={}
            for name in rows[0]["tests"]:
                results=[r["tests"][name]['result'] for r in rows]
                outcomes=Counter(results)
                if set(results)-{'false','tn'}:
                    joint=[r['quality'] and z=='correct' for r,z in zip(rows,results,strict=True)]
                    if name=='R6/0.001':
                        passed[a]=joint
                    outcomes['joint']=sum(joint)
                    outcomes['ci']=list(binomtest(sum(joint),len(joint)).proportion_ci())
                tests[name]=dict(outcomes)
            summaries.append(dict(model=m,arm=a,n=len(rows),rules=tests,
                strict=sum(r['label']=='1111' for r in rows),
                criteria=[sum(r['label'][i]=='1' for r in rows) for i in range(4)],
                facts=sum(r['facts'] for r in rows),quality=sum(r['quality'] for r in rows),
                seconds=sum(r['seconds'] for r in records),tokens=sum(r['tokens'] for r in records),
                sampler=sum(r['sampler'] for r in records),forwards=sum(r['forwards'] for r in records),
                capped=sum(r['capped'] for r in records),
                reading_ms=np.percentile([r['cpu_ms'] for r in rows],[50,95]).tolist()))
        c=Counter(''.join(str(int(v)) for v in q)
                  for q in zip(passed['entities'],passed['local16'],strict=True))
        discord=c['10']+c['01']
        p=binomtest(c['10'],discord).pvalue if discord else 1.
        comparisons.append(dict(model=m,entities_vs_local=dict(c),p=p,adjusted=min(1.,p*2)))
    return summaries,comparisons


def process(profile,manual,tok,out):
    assert set(manual)=={r['id'] for r in profile['records'] if not r['auto']}
    assert all(type(v[0]) is bool and isinstance(v[1],str) and v[1] for v in manual.values())
    vocab=vocabulary(tok)
    readers={k:JointReader(vocab,JointKey.demo(k)) for k in KEYS}
    details=[score(r,readers[KEYS[r["source"]]],manual) for r in profile['records']]
    summaries,comparisons=aggregate(profile,details)
    for s in summaries:
        print(s['model'],s['arm'],s['criteria'],s['facts'],s['quality'],s['rules']['R6/0.001'])
    print(comparisons)
    out.write_text(json.dumps(dict(rows=summaries,details=details,comparisons=comparisons),
                              ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('models',type=Path)
    p.add_argument('--prepare',nargs=2,type=Path,metavar=('ROOT','GRADES'))
    a=p.parse_args()
    if a.prepare:
        prepare(a.prepare[0],a.models,a.prepare[1],a.out)
    else:
        process(json.loads((a.out/'answers.json').read_bytes()),json.loads((a.out/'manual.json').read_bytes()),
                a.models/'Qwen3-0.6B/tokenizer.json',a.out/'paired.json')
