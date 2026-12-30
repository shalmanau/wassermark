"""Measure the limits of independent filtering. Exclude all rejected writes."""
import json
from pathlib import Path
import sys
from wassermark.meaning_span import Focus,Suggestion
from wassermark.meaning_text import estimate,encode,words


def analyze(work):
    rows=list(map(json.loads,(work/'span_proposals.jsonl').read_text().splitlines()))
    scores={(i,k):(a,b,c) for i,k,a,b,c in map(json.loads,(work/'span_t5.jsonl').read_text().splitlines())}
    result=[]
    assert len(rows)==6
    for r in rows:
        s=r['text']
        options=r['options']
        record=dict(id=r['id'],words=len(words(s)),positions=r['positions'],pairs=len(options),seconds=round(r['time'],3))
        good=[]
        for i,z in enumerate(options):
            fluency,direct,reverse=scores[r['id'],i]
            z['focus']=Focus(**z['focus'])
            p=Suggestion(**z)
            if direct>-2.0 and reverse>-3 and fluency>-1.2:
                good.append((i,p.focus.choose(p.alt),p.focus.original,p.alt))
        for name,group in [('gate',good),('single',[x for x in good if ' ' not in x[2]+x[3]])]:
            edits=[e for _,e,_,_ in group]
            packet=encode(s,'h',edits)
            record[name]=dict(n=len(group),bits=round(estimate(s,edits),4),success=bool(packet),
                              ids=[i for i,*_ in group])
        result.append(record)
    return result


if __name__=='__main__':
    data=analyze(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(data,indent=2)+'\n')
    print(*(sum(r[k] for r in data) for k in ('words','positions','pairs','seconds')))
    print([(r['gate']['bits'],r['single']['bits']) for r in data])
