"""Re-score all matched local suggestions with S93 and the independent base T5."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from wassermark.meaning_editor import Proposal, sentences
from wassermark.meaning_models import Models
from wassermark.meaning_span import Focus, Suggestion


def blocks(work):
    rows=list(map(json.loads,(work/'span_proposals.jsonl').read_text().splitlines()))
    assert len(rows)==6
    for r in rows:
        positions=list(sentences(r['text']))
        for i,z in enumerate(r['options']):
            z['focus']=Focus(**z['focus'])
            p=Suggestion(**z)
            ed=p.focus.choose(p.alt)
            offset,s=next((a,x) for a,x in positions if a<=ed.start<ed.end<=a+len(x))
            t=s[:ed.start-offset]+ed.text+s[ed.end-offset:]
            yield r['id'],i,Proposal(s,t,ed,offset,'lex',asdict(p))


def grade(root,work):
    start=time.monotonic()
    models=Models(root,threads=1)
    out=work/'span_t5.jsonl'
    done={tuple(json.loads(x)[:2]) for x in out.read_text().splitlines()} if out.exists() else set()
    jobs=[q for q in blocks(work) if q[:2] not in done]
    models.compare([r for _,_,r in jobs])
    jobs.sort(key=lambda t:(-min(t[2].meta['forward'],t[2].meta['backward'])-t[2].fluency*.3))
    with out.open('a') as f:
        for i in range(0,len(jobs),48):
            chunk=jobs[i:i+48]
            models.conditional([r for _,_,r in chunk])
            for doc,k,r in chunk:
                print(json.dumps([doc,k,r.fluency,r.direct,r.reverse]),file=f)
            f.flush()
            print(i+len(chunk),len(jobs),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':grade(*map(Path,sys.argv[1:]))
