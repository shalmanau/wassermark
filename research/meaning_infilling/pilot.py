"""Score writer-only candidates, caching only local public research results."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from wassermark.meaning_editor import sentences
from wassermark.meaning_models import Graph
from wassermark.meaning_span import focuses,SpanModel


def run(args):
    g=Graph(args.models/'graph.json')
    m=SpanModel(args.models/'infilling',args.threads)
    rows=json.loads(args.corpus.read_bytes())
    with args.output.open('w') as stream:
        for i,r in enumerate(rows[:args.count]):
            t=time.perf_counter()
            s=r.get('text') or ' '.join(r['sentences'])
            positions=[f for a,x in sentences(s) for f in focuses(x,a,g,args.span)]
            candidates=list(m.suggest(positions,g,beams=args.beams,matched_only=not args.all))
            elapsed=time.perf_counter()-t
            print(r['id'],len(positions),len(candidates),sum(z.agree for z in candidates),round(elapsed,2),flush=True)
            out=dict(id=r['id'],text=s,positions=len(positions),time=elapsed,
                     options=[asdict(z) for z in candidates])
            print(json.dumps(out,ensure_ascii=False),file=stream,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for v in ('models','corpus','output'):a.add_argument(v,type=Path)
    a.add_argument('--all',action='store_true')
    a.add_argument('--beams',type=int,default=5)
    a.add_argument('--span',type=int,default=1)
    a.add_argument('--threads',type=int,default=1)
    a.add_argument('--count',type=int,default=6)
    run(a.parse_args())
