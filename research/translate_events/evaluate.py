"""Preregistered paired and fresh tests of the translation channel."""
from collections import Counter
import json
from pathlib import Path
from scipy.stats import binomtest

from .blind import load,grades
from .tasks import HERE,fresh,previous,TARGETS
from research.independent_editor.evaluate import outcomes,summarize
from wassermark.event_text import EventText,extract
from wassermark.event_code import EventKey,Q,EXTENDED
from wassermark.event_extra import extract as extended_extract


def paired(a,b,k):
    counts=Counter(f'{int(x)}{int(y)}' for x,y in zip(a,b,strict=True))
    discordant=counts['01']+counts['10']
    p=binomtest(counts['10'],discordant).pvalue if discordant else 1.
    return dict(pairs=dict(counts),gain=(counts['10']-counts['01'])/len(a),p=p,adjusted=min(1.,k*p))


def audit(group,labels,model):
    values=[(r,labels[model,r['id']]) for r in group if (model,r['id']) in labels]
    assert len(values)==6
    return dict(grades={r['id']:grade for r,grade in values},
                criteria=[sum(g[i]=='1' for _,g in values) for i in range(3)],
                strict=sum(g=='111' for _,g in values),
                exact=sum(g=='111' and r['tests']['robust']=='correct' for r,g in values))


def correct(group,method='robust'):
    return [r['tests'][method]=='correct' for r in group]


def evaluate(root=HERE):
    labels=grades(root/'ratings')
    meta,edited=load(root)
    prior=json.loads((HERE.parent/'independent_editor'/'results.json').read_bytes())['details']
    details=[]
    for i,c in enumerate(previous()+fresh()):
        new=i>=132
        reader=EventText(EventKey.demo(c['seed'],q=EXTENDED if new else Q),version='plus' if new else 'c')
        for j,tag in enumerate(TARGETS):
            r=outcomes(c,reader,edited[2*i+j],'to_'+tag,
                       extractor=extended_extract if new else extract,compare_short=not new)
            details.append(dict(r,set='fresh' if new else 'paired'))
    report={}
    for subset in ('paired','fresh'):
        for dst in TARGETS:
            tag='to_'+dst
            group=[r for r in details if r['set']==subset and r['kind']==tag]
            marked=[r for r in group if r['bits'] is not None]
            assert len(marked)==108 and len(group)==132
            rows=[summarize([r for r in group if r['bits']==w],w if w is not None else "plain")
                  for w in [None,*range(0,65,8)]]
            failures=[r['id'] for r,ok in zip(marked,correct(marked),strict=True) if not ok]
            total=summarize(marked,'all')
            total.pop('paired')
            result=dict(total=total,widths=rows,failures=failures,blind=audit(marked,labels,'mt'))
            if subset=='paired':
                phi=[r for r in prior if r['kind']==tag and r['bits'] is not None]
                assert [r['i'] for r in phi]==[r['i'] for r in marked]
                result['old_blind']=audit(phi,labels,'phi')
                result['number']=paired(correct(marked),correct(phi),4)
                result['facts']=paired([r['matches'] for r in marked],[r['matches'] for r in phi],4)
            else:
                result['substitutions']=paired(correct(marked),correct(marked,'loss'),2)
            report[subset+'_'+tag]=result
            print(subset,tag,'tests',total['tests'],'all triples',total['same_events'],
                  'clean',rows[0]['tests']['robust'],'p95',round(total['ms'][1],3))
            print([r['tests']['robust'].get('correct',0) for r in rows[1:]],'blind',result['blind'],
                  result.get('old_blind',''))
            print({k:v for k,v in result.items() if k in ('number','facts','substitutions')})
    return dict(run=meta,report=report,details=details)


if __name__=="__main__":
    import sys
    Path(sys.argv[1]).write_text(json.dumps(evaluate(),indent=2)+"\n")
