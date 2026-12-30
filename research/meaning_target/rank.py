from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import random
import sys
import time

from wassermark.meaning_editor import Proposal
from wassermark.meaning_models import Models
from wassermark.meaning_text import Edit,SEED,estimate,words
from research.meaning_teacher.evaluate import send
from .analyze import HERE


def cost(r):
    return 1+.17*abs(len(words(r.s))-len(words(r.t)))+.35*max(0,-r.fluency)+max(0,-min(r.direct,r.reverse))


def run(w,split):
    root=w/('target-'+split)
    before=json.loads((root/'private.json').read_text())
    refs=before['refs']
    docs={r['id']:r['text'] for r in json.loads((w/'dev.json').read_text())}
    start=time.monotonic()
    models=Models(w/'runtime',threads=1)
    records={k:Proposal(x['s'],x['t'],Edit(**x['edit']),0,'lex') for k,x in refs.items()}
    models.compare(records.values())
    models.conditional(records.values())
    elapsed=time.monotonic()-start
    stats={}
    for name,s in docs.items():
        local={k:r for k,r in records.items() if refs[k]['doc']==name}
        if not local:continue
        row={}
        for mode in ('soft','hard'):
            opts={k:replace(r.edit,cost=cost(r)) for k,r in local.items()
                  if mode=='soft' or (min(r.direct,r.reverse)>=-3 and r.fluency>=-1)}
            edits=list(opts.values())
            q=send(s,edits,'h',SEED)
            for k,e in opts.items():
                if q and e in q.edits:refs[k][mode]=True
            row[mode]=dict(n=len(opts),written=bool(q),bound=round(estimate(s,edits),3),
                       selected=len(q.edits) if q else 0)
        stats[name]=row
        print(name,row,flush=True)
    for k,r in refs.items():
        r['scores']=[round(q,4) for q in (records[k].direct,records[k].reverse,records[k].fluency)]
    keep=set(before['subset']) | {k for k,r in refs.items() if r.get('soft') or r.get('hard')}
    keys=sorted(keep)
    random.Random(474).shuffle(keys)
    path=root/'rank-review.jsonl'
    with path.open('w') as stream:
        for i,k in enumerate(keys):
            r=refs[k]
            print(json.dumps(dict(id=split[0]+str(i),before=r['s'],after=r['t']),ensure_ascii=False),file=stream)
    (root/'rank-private.json').write_text(json.dumps(dict(refs=refs,subset=keys),ensure_ascii=False))
    result=dict(n=len(refs),review=len(keys),seconds=round(elapsed,3),docs=stats,audit=sha256(path.read_bytes()).hexdigest())
    (HERE/('rank-'+split+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
