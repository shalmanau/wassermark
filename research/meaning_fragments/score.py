"""Public development alternatives only. Re-use the exact editor scoring path."""
from pathlib import Path
import json
import sys
import time
from wassermark.meaning_editor import Proposal
from wassermark.meaning_models import Models
from wassermark.meaning_text import Edit


def evaluate(w,output):
    rows=json.loads((w/'stage2-audit.json').read_text())
    model=Models(w/'runtime',threads=1)
    t=time.monotonic()
    out=[]
    for i in range(0,len(rows),80):
        part=rows[i:i+80]
        props=[Proposal(r['s'],r['t'],Edit(**r['edit']),r['offset'],'lex') for r in part]
        model.compare(props)
        model.conditional(props)
        for r,q in zip(part,props):
            out.append(dict(id=r['id'],doc=r['doc'],qwen=r['qwen'],t5=r['t5'],
                direct=round(q.direct,5),reverse=round(q.reverse,5),fluency=round(q.fluency,5)))
        print(i,len(out),round(time.monotonic()-t,2),flush=True)
        output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':evaluate(*map(Path,sys.argv[1:]))
