"""Measure actual extraction on preselected message strings, without editorial claims."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import sys
import time

from wassermark.meaning_text import Edit, estimate,words
from wassermark.meaning_style import filtered,guarded,conflict
from wassermark.meaning_protocol import read,choose,protected,Conflict

FOLDER=Path(__file__).parent
MAIL=('h','я','hu','да','Сова','6wYqT2Zp','036cf7c6aea61b1f')


def send(text,msg,edits,short,safe):
    def write(opts):
        return protected(text,msg,opts) or choose(text,msg,opts,short=short)
    result=guarded(text,edits,write) if safe else write(edits)
    if not result:return None,None
    got=read(result.text)
    if not got or isinstance(got,Conflict) or got.message!=msg or got.corrected:
        raise ValueError('failed cold reading')
    return dict(code=got.method,edits=len(result.edits),year=sum('year' in e.kind for e in result.edits),
                pronoun=sum(e.kind.startswith('subject_') for e in result.edits),
                sha=sha256(result.text.encode()).hexdigest()), result.text


def corpus(w,split):
    rows=json.loads((w/'capacity.json').read_text())
    bank=(w/'capacity_bank/bank.jsonl').read_text().splitlines()
    for r,line in zip(rows,bank,strict=True):
        if r['split']!=split:continue
        output=json.loads(line)
        assert r['id']==output['id']
        assert sha256(r['text'].encode()).hexdigest()==r['sha256']
        yield r,[Edit(**e) for e in output['edits']]


def run(w,split):
    output=FOLDER/(split+'.json')
    rows=[]
    t=time.monotonic()
    private=[]
    for i,(r,options) in enumerate(corpus(w,split)):
        s=r['text']
        report={k:r[k] for k in ('id','words','target')}
        memo={}
        for variant,edits in [('v4',options),('v5',filtered(s,options))]:
            if variant=='v5' and edits==options and not any(e.kind.startswith('subject_') for e in options):
                report[variant]=report['v4']
                continue
            info=dict(n=len(edits),bound=round(estimate(s,edits),4),kinds=Counter(e.kind for e in edits),packets={})
            for msg in MAIL:
                value,text=send(s,msg,edits,False,variant=='v5')
                if value:
                    info['packets'][msg]=value
                    private.append(dict(id=r['id'],variant=variant,msg=msg,text=text))
                if len(msg)==1:
                    if value and value['code'] in ('A','D'):
                        v,marked=value,text
                    else:v,marked=send(s,msg,edits,True,variant=='v5')
                    if v:
                        info['packets'][msg+'?']=v
                        private.append(dict(id=r['id'],variant=variant,msg=msg+'?',text=marked))
            report[variant]=info
        rows.append(report)
        if i%20==19:
            print(i+1,round(time.monotonic()-t,2),flush=True)
            output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
            (w/(split+'-119.json')).write_text(json.dumps(private,ensure_ascii=False))
    for k in ('v4','v5'):
        counts=Counter(p for r in rows for p in r[k]['packets'])
        print(k,dict(counts),flush=True)


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
