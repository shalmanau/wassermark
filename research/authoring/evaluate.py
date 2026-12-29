"""Signal, timing, relation fidelity and blinded quality after the two audits."""
import json
from collections import Counter
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from wassermark.joint_reader import JointKey,JointReader
from wassermark.prose_generate import vocabulary
from .blind import MODELS,ratings
from .workload import ARMS,parameters,HERE,task,final


def run(root,tokenizer,out):
    labels=ratings(root/"ratings")
    review=json.loads((root/"manual.json").read_bytes())
    profile=json.loads((root/"answers.json").read_bytes())
    assert set(review)=={r['id'] for r in profile['records'] if not r['auto']}
    vocab=vocabulary(tokenizer)
    readers={}
    details=[]
    for r in profile["records"]:
        i,a,m=r['source'],r['arm'],r['model']
        assert r['grade']==labels[i,m,a]
        assert task(i,a)['prefix']==r['prefix'] and r['text']==final(i,a,r['raw'])
        facts=r["auto"] or review[r['id']][0]
        passed=r['grade']=='1111' and facts
        seed,value,_,_=parameters(i)
        if seed not in readers:
            readers[seed]=JointReader(vocab,JointKey.demo(seed))
        reader=readers[seed]
        t=time.process_time_ns()
        scores=reader.evaluate(r['text'])
        elapsed=(time.process_time_ns()-t)/1.e6
        results={}
        for alpha in (.001,.01):
            for name,hit in [('R6',scores.decide(alpha)),('S17',reader.entities.detect(r['text'],alpha=alpha))]:
                status=('false' if hit.detected else 'tn') if a=="plain" else (
                        'refused' if not hit.detected else 'correct' if (hit.bits,hit.value)==(16,value) else 'wrong')
                results[f"{name}/{alpha}"]=dict(result=status,p=hit.p,reason=hit.reason)
        joint=passed and results['R6/0.001']['result']=='correct'
        details.append(dict(id=r['id'],i=i,model=m,arm=a,label=r['grade'],facts=facts,
                            quality=passed,joint=joint,tests=results,cpu_ms=elapsed))
    summaries=[]
    pairs=[]
    for model in MODELS:
        comparison={}
        for arm in ARMS:
            records=[r for r in profile['records'] if (r['model'],r['arm'])==(model,arm)]
            rows=sorted((r for r in details if (r['model'],r['arm'])==(model,arm)),key=lambda r:r['i'])
            assert len(records)==len(rows)==16
            joint=sum(r['joint'] for r in rows)
            comparison[arm]=[r['joint'] for r in rows]
            tests={name:dict(Counter(r['tests'][name]['result'] for r in rows)) for name in rows[0]['tests']}
            metrics=dict(model=model,arm=arm,n=len(rows),tests=tests,
                 criteria=[sum(r['label'][i]=='1' for r in rows) for i in range(4)],
                 facts=sum(r['facts'] for r in rows),strict=sum(r['label']=='1111' for r in rows),
                 quality=sum(r['quality'] for r in rows),
                 joint=None if arm=='plain' else joint,
                 ci=None if arm=='plain' else list(binomtest(joint,len(rows)).proportion_ci()),
                 seconds=sum(r['seconds'] for r in records),tokens=sum(r['tokens'] for r in records),
                 final_tokens=sum(r['final_tokens'] for r in records),forwards=sum(r['forwards'] for r in records),
                 capped=sum(r['capped'] for r in records),
                 ms=np.percentile([r['cpu_ms'] for r in rows],[50,95]).tolist())
            summaries.append(metrics)
            print(model,arm,metrics['criteria'],metrics['facts'],metrics['quality'],metrics['joint'],
                  metrics['tests']['R6/0.001'],metrics['capped'],metrics['tokens'],metrics['final_tokens'])
        for arm in ('alias','prefix'):
            c=Counter(''.join(str(int(v)) for v in obs)
                      for obs in zip(comparison[arm],comparison['direct'],strict=True))
            d=c['10']+c['01']
            p=binomtest(c['10'],d).pvalue if d else 1.
            pairs.append(dict(model=model,left=arm,right="direct",counts=dict(c),p=p,adjusted=min(1.,4*p)))
    print(pairs)
    out.write_text(json.dumps(dict(rows=summaries,pairs=pairs,details=details),indent=2)+"\n")


if __name__=="__main__":
    run(HERE,Path(sys.argv[1]),Path(sys.argv[2]))
