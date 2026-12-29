"""Prespecified S23-E outcomes. Keep semantic errors distinct from payload errors."""
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import binomtest

from .blind import load,grades
from .tasks import HERE,cases,INSTR
from research.aligned_entities.run_two import unordered
from wassermark.event_text import EventText,extract
from wassermark.event_code import EventKey,plan


def status(marked,correct,detected):
    if not marked:
        return 'false' if detected else 'tn'
    return ('correct' if correct else 'wrong') if detected else 'refusal'


def outcomes(c,reader,r,tag,*,extractor=extract,compare_short=True):
    body=r["text"]
    start=time.process_time_ns()
    rows=extractor(body)
    result=reader.read(rows)
    ms=(time.process_time_ns()-start)/1e6
    m=c['marked']
    correct=result.data==c['data']
    expect=c['events']
    if tag=='redact':
        expect=tuple((a,None,x) for a,b,x in expect)
    equivalent=Counter(expect)==Counter(rows)
    zero=result.detected and result.mismatches==0
    full=zero and result.observed==result.size*3
    tests=dict(robust=status(m,correct,result.detected),loss=status(m,correct,zero),
               full=status(m,correct,full))
    if compare_short and c['n']==2:
        code,p=unordered(reader,rows)
        tests['S17_001']=status(m,c['data']==code,p<=.001)
        tests['S17_01']=status(m,c['data']==code,p<=.01)
    shape=plan(len(rows),result.observed,reader.version)[0]
    return dict(id=r['id'],i=c['i'],kind=tag,n=c['n'],bits=len(c['data'] or b'')*8 if m else None,
                censored=r['capped'],matches=equivalent,rows=len(rows),available=bool(shape),observed=result.observed,
                tests=tests,received=result.data.hex() if result.data is not None else None,
                recognized=result.size,mismatch=result.mismatches,reason=result.reason,p=result.p,cpu_ms=ms)


def summarize(records,who):
    tests={}
    for name in sorted(set(k for row in records for k in row['tests'])):
        c=Counter(row['tests'][name] for row in records if name in row['tests'])
        tests[name]=dict(c)
    n=len(records)
    win=tests['robust'].get('correct',0)
    ci=list(binomtest(win,n).proportion_ci()) if who!='plain' else None
    d=dict(group=who,n=n,capped=sum(r['censored'] for r in records),
           eligible=sum(r['available'] for r in records),
           same_events=sum(r['matches'] for r in records),
           correct_and_same=sum(r['matches'] and r['tests']['robust']=='correct' for r in records),
           correct_ci=ci,tests=tests,ms=np.percentile([r["cpu_ms"] for r in records],[50,95,99]).tolist())
    if who=='all':
        c=Counter(''.join(str(int(r['tests'][x]=='correct')) for x in ('robust','loss')) for r in records)
        discord=c['10']+c['01']
        d['paired']=dict(pairs=dict(c),delta=(c['10']-c['01'])/n,
                         adjusted=min(1.,4*binomtest(c['10'],discord).pvalue) if discord else 1.)
    return d


def run(root,grade_dir,out):
    labels=grades(grade_dir)
    meta,edited=load(root)
    details=[]
    for c in cases():
        reader=EventText(EventKey.demo(c['seed']))
        for j,tag in enumerate(INSTR):
            details.append(outcomes(c,reader,edited[4*c['i']+j],tag))
    report={}
    for tag in INSTR:
        group=[r for r in details if r['kind']==tag]
        rows=[summarize([r for r in group if r['bits']==w],w if w is not None else "plain")
              for w in [None,*range(0,65,8)]]
        total=summarize([r for r in group if r["bits"] is not None],"all")
        manual=[(r,labels[r['id']]) for r in group if r['id'] in labels]
        assert len(manual)==6
        blind=dict(grades={r['id']:grade for r,grade in manual},
                   criteria=[sum(g[i]=='1' for _,g in manual) for i in range(3)],
                   strict=sum(g=='111' for _,g in manual),
                   correct_and_strict=sum(g=='111' and r['tests']['robust']=='correct' for r,g in manual))
        report[tag]=dict(total=total,widths=rows,blind=blind)
        print(tag,total['tests']['robust'],total['tests']['loss'],total['paired'],
              "same",total['same_events'],"blind",blind['criteria'],blind['strict'])
        print([r['tests']['robust'] for r in rows])
    out.write_text(json.dumps(dict(report=report,details=details,run=meta),indent=2)+"\n")


if __name__=="__main__":
    import sys
    run(*map(Path,sys.argv[1:4]))
