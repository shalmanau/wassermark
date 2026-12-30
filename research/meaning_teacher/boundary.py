"""S132. Same alternatives and channel, vary only boundary conflicts."""
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys
import time

from wassermark.meaning_boundary import plan,columns
from wassermark.meaning_select import capacity
from wassermark.meaning_text import _Profile, _pieces, SEED
from .evaluate import check,docs,valid,Edit,HERE


def run(w):
    output=w/'boundary'
    output.mkdir(exist_ok=True)
    stats=[]
    for r in docs(w):
        long=r['paragraphs']==9
        name=r['id']
        s=r['text']
        bank=w/('teacher-long' if long else 'teacher')/(name+'.json')
        first=w/('long-packets' if long else 'teacher-packets')/(name+'-out.json')
        if not (bank.exists() and first.exists()):continue
        prior=json.loads(first.read_text())
        if prior['input']!=sha256(bank.read_bytes()).hexdigest():
            raise ValueError('input changed')
        summary=output/(name+'-out.json')
        if summary.exists() and json.loads(summary.read_text())['input']==prior['input']:
            stats.append(json.loads(summary.read_text()))
            continue
        choices=[e for e in map(lambda a:Edit(**a),json.loads(bank.read_text())) if valid(s,e)]
        p=_pieces(s)
        opts,_=columns(_Profile(p,False,SEED),choices,83)
        report=dict(id=name,input=prior['input'],paragraphs=r['paragraphs'],
                    old_bound=prior['bound'],bound=round(capacity(opts),4),trials=[])
        if long:prior_trials=prior['trials'][-5:]
        else:prior_trials=prior['trials'][:1]
        for trial in prior_trials:
            mail=trial['payload']
            t=time.monotonic()
            q=plan(s,mail,choices,protect=True) or plan(s,mail,choices,protect=False)
            elapsed=round(time.monotonic()-t,4)
            rec=check(q,mail,SEED,True)
            if q:(output/(name+'-'+mail+'.json')).write_text(json.dumps(asdict(q),ensure_ascii=False))
            orig=trial['result']
            report['trials'].append(dict(payload=mail,old=orig and orig['mode'],seconds=elapsed,result=rec))
            print(name,prior['bound'],report['bound'],mail,orig and orig['mode'],rec and rec['mode'],
                  rec and rec['edits'],elapsed,flush=True)
        stats.append(report)
        summary.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        (HERE/'boundary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
    (HERE/'boundary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]))
