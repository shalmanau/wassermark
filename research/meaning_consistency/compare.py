"""Report coverage, agreement with S91 diagnostics, and blinded assessment separately."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

from .blind import anonymize, digest, permutation
from .discrimination import compare_class
from .capacity import per_document
from .ranking import POOLS, human_groups, order
from .records import FILES, PROJECT, attach, checksum


def write_csv(destination,records):
    assert records
    with destination.open('w') as f:
        out=csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def stats(rows, indexes):
    sample=[rows[i] for i in indexes]
    assert sample and len(indexes)==len(set(indexes))
    return dict(n=len(sample), same=sum(r['same']>0 for r in sample),
                smooth=sum(r['smooth']>0 for r in sample),
                both=sum(r['same']>0 and r['smooth']>0 for r in sample),
                articles=len({r['doc'] for r in sample}),
                original=len({r['sid'] for r in sample}),
                same_visible=sum(r['exact'] for r in sample),
                same_tokens=sum(r['exact_tokens'] for r in sample),
                signal=sum(r['signal'] for r in sample),
                signal_both=sum(r['signal'] and r['same']>0 and r['smooth']>0 for r in sample),
                ru_words=round(mean(r['nwords'] for r in sample),3),
                en_tokens=round(mean((r['nu']+r['nv'])/2 for r in sample),3))


def machine(rows):
    exact=[i for i,r in rows.items() if r['exact']]
    exact_tokens=[i for i,r in rows.items() if r['exact_tokens']]
    signal=[i for i,r in rows.items() if r['signal']]
    complete=[]
    for group,idx in [('all',list(rows)),('same_visible',exact),('same_tokens',exact_tokens),
                      ('different',[i for i in rows if i not in exact]),('signal',signal)]:
        if idx:
            complete.append(dict(pool=group,method='full',**stats(rows,idx)))
    for pool in POOLS:
        ranked=order(rows.values(),pool)
        for size in sorted({10,25,50,100,200,len(exact)}):
            if not size or size>len(ranked['fwd']):
                continue
            for key,ids in ranked.items():
                complete.append(dict(pool=pool, method=key, **stats(rows,ids[:size])))
    return complete


def documents(rows):
    complete=[]
    for doc in sorted({r['doc'] for r in rows.values()}):
        cohort=[r for r in rows.values() if r['doc']==doc]
        for pool in ('all','signal'):
            ranked=order(cohort,pool)
            for size in (10,25):
                if size>len(ranked['fwd']):
                    continue
                for key,ids in ranked.items():
                    complete.append(dict(doc=doc,pool=pool,method=key,**stats(rows,ids[:size])))
    return complete


def review(rows,ratings,raw=True):
    check=json.loads(ratings.read_text())
    if raw:
        prompts,mapping = anonymize(rows)
        assert check['sha256']==digest(prompts)
    else:
        mapping=permutation(human_groups(rows))
    assert len(check['rows'])==len(mapping)
    evaluations={}
    for n,((i,swapped),item) in enumerate(zip(mapping,check['rows'],strict=True),1):
        number,equal,left,right,reason=item
        assert number==n and equal in ('=','?','!') and left in (0,1) and right in (0,1)
        assert reason.strip()
        source,change = (right,left) if swapped else (left,right)
        evaluations[i]=dict(number=number, equal=equal, source=source, change=change, reason=reason)
    groups=human_groups(rows)
    samples={'sample':list(evaluations),**{k:v[:10] for k,v in groups.items()}}
    for name,predicate in [('exact',lambda r:r['exact']),('signal',lambda r:r['signal'])]:
        items=[i for i in evaluations if predicate(rows[i])]
        if items:
            samples[name]=items

    def summary(name,ids):
        norm=[evaluations[i] for i in ids]
        counts=Counter(r['equal'] for r in norm)
        return dict(group=name,n=len(ids),equivalent=counts['='],doubt=counts['?'],changed=counts['!'],
                    natural=sum(r['change'] for r in norm),
                    usable=sum(r['equal']=='=' and r['change'] for r in norm),
                    distinct_sources=len({rows[i]['sid'] for i in ids}),
                    qwen_agree=sum((evaluations[i]['equal']=='=')==(rows[i]['same']>0) for i in ids),
                    qwen_same=sum(rows[i]['same']>0 for i in ids),
                    qwen_both=sum(rows[i]['same']>0 and rows[i]['smooth']>0 for i in ids),
                    qwen_false_same=sum(rows[i]['same']>0 and evaluations[i]['equal']=='!' for i in ids))

    audit=[]
    for i,r in evaluations.items():
        raw=rows[i]
        audit.append(dict(id=i,doc=raw['doc'],i=raw['i'],**r,
                          qwen_same=int(raw['same']>0),qwen_smooth=int(raw['smooth']>0),
                          exact=int(raw['exact']),signal=int(raw['signal']),
                          top=' '.join(k for k,v in groups.items() if i in v[:10])))
    return [summary(k,ids) for k,ids in samples.items()],audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--report',type=Path,default=PROJECT/'scores.json')
    parser.add_argument('--ratings',type=Path,default=PROJECT/'ratings.json')
    args=parser.parse_args()
    rows=attach(args.work,args.report)
    results, log=review(rows,args.ratings)
    args.output.mkdir(exist_ok=True,parents=True)
    write_csv(args.output/'machine.csv',machine(rows))
    write_csv(args.output/'articles.csv',documents(rows))
    write_csv(args.output/'discrimination.csv',compare_class(rows))
    write_csv(args.output/'capacity.csv',per_document(rows))
    write_csv(args.output/'review.csv',results)
    write_csv(args.output/'assignments.csv',log)
    # The compact score table also supports independent verification without model files.
    details=[]
    for r in rows.values():
        vals={k:r[k] for k in ('id','doc','i','sid','nwords','same','smooth','align','fwd')}
        details.append(vals)
    meta=dict(inputs={k:checksum(args.work/k) for k in FILES},rows=details)
    (args.output/'controls.json').write_text(json.dumps(meta,separators=(',',':'))+'\n')
    print('Evaluated',len(rows),'lexical pairs, including',len(log),'blinded pairs')


if __name__=='__main__':
    main()
