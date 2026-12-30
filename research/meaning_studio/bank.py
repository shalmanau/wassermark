"""Measure sender proposals on the public corpus only. No private requests."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import math
import time
from collections import Counter

from wassermark.meaning_editor import Editor,accept,shortlist
from wassermark.meaning_text import decode,encode,estimate,words,Edit
from wassermark.meaning_mentions import mention_edits


def clean(v):
    if isinstance(v,dict):
        return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):
        return [clean(x) for x in v]
    if isinstance(v,float):
        return v if math.isfinite(v) else None
    return v


def evaluate(writer,row):
    start=time.monotonic()
    text=row.get('text') or ' '.join(row['sentences'])
    records=writer.inspect(text)
    allowed=[r for r in records if accept(r)]
    warm=time.monotonic()-start
    edits=[accept(r) for r in allowed]
    named=list(mention_edits(text))
    packet=encode(text,'h',edits)
    summary=dict(id=row['id'],words=len(words(text)),proposals=len(records),
                 per_method=dict(Counter(r.mode for r in allowed)),count=len(edits),
                 bound=round(estimate(text,edits),3),bound_names=round(estimate(text,edits+named),3),
                 success=bool(packet),seconds=round(warm,3))
    if packet:
        assert decode(packet.text).message=='h'
    print(summary,flush=True)
    return dict(summary=summary,text=text,edits=[asdict(x) for x in edits],
                names=[asdict(x) for x in named],records=[asdict(x) for x in records],
                packet=asdict(packet) if packet else None)


def run(args):
    writer=Editor(args.models,seconds=args.seconds,threads=args.threads)
    start=time.monotonic()
    writer.load()
    print('ready',round(time.monotonic()-start,3),flush=True)
    args.output.mkdir(exist_ok=True,parents=True)
    results=[]
    for src in args.corpus:
        batch=json.loads(src.read_bytes())
        for row in batch[:args.count]:
            data=evaluate(writer,row)
            results.append(data['summary'])
            (args.output/(row['id']+'.json')).write_text(json.dumps(clean(data),ensure_ascii=False,allow_nan=False))
            (args.output/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('models',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('corpus',type=Path,nargs='+')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seconds',type=int,default=160)
    p.add_argument('--count',type=int,default=6)
    run(p.parse_args())
