"""Public development and test corpus runner for the local prose editor."""
from __future__ import annotations
from dataclasses import asdict
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from wassermark.meaning_editor import Editor,allowed
from wassermark.meaning_text import estimate,encode,decode,words
from wassermark.meaning_short import tentative,write_short
from .bank import clean


def run(args):
    writer=Editor(args.models,seconds=args.seconds,threads=args.threads)
    start=time.monotonic()
    writer.load()
    print('warm',round(time.monotonic()-start,3),flush=True)
    args.output.mkdir(exist_ok=True,parents=True)
    results=[]
    for src in args.corpus:
        rows=json.loads(src.read_bytes())
        if args.reverse:rows.reverse()
        for row in rows[:args.count]:
            path=args.output/(row['id']+'.json')
            if path.exists():
                results.append(json.loads(path.read_bytes())['summary'])
                continue
            s=row.get('text') or ' '.join(row['sentences'])
            t=time.monotonic()
            fast=list(writer.fast_edits(s,t+args.seconds))
            fast_time=time.monotonic()-t
            records=writer.inspect(s,deadline=t+args.seconds,include_grammar=False)
            edits=fast+[ed for p in records if (ed:=allowed(p)) is not None]
            seconds=time.monotonic()-t
            digest=dict(id=row['id'],words=len(words(s)),fast=len(fast),
                        fast_bound=round(estimate(s,fast),3),fast_time=round(fast_time,3),
                        count=len(edits),upper=round(estimate(s,edits),3),seconds=round(seconds,3),
                        kinds=Counter(e.kind for e in edits))
            variants=[]
            labels=[]
            for msg in ('h','я','hu','да','Река','6wYqT2Zp'):
                q=encode(s,msg,edits)
                mode=None
                if q and q.edits:
                    assert decode(q.text).message==msg
                    mode='A' if q.protected else 'B'
                elif len(msg)==1:
                    q=write_short(s,msg,edits)
                    if q:
                        assert tentative(q.text)==msg
                        mode='C'
                labels.append(mode or '-')
                variants.append(asdict(q) if q else None)
            digest.update(example=''.join(labels))
            print(row['id'],digest['words'],digest['count'],digest['fast_bound'],digest['upper'],
                  digest['example'],round(seconds,1),flush=True)
            data=dict(text=s,summary=digest,edits=[asdict(x) for x in edits],
                      records=[asdict(x) for x in records],outputs=variants)
            path.write_text(json.dumps(clean(data),ensure_ascii=False,allow_nan=False))
            results.append(digest)
            (args.output/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('models',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('corpus',type=Path,nargs='+')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seconds',type=int,default=120)
    p.add_argument('--count',type=int,default=12)
    p.add_argument('--reverse',action='store_true')
    run(p.parse_args())
