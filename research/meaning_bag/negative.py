"""A union with frozen S117 results. Only counts and indices leave this process."""
from pathlib import Path
import sys
import time
import json
from research.meaning_protocol.controls import russian,documents,KEYS,wilson
from wassermark.meaning_text import words
from .code import Bag

HERE=Path(__file__).parent


def run(path):
    corpus='russian' if path.suffix=='.parquet' else 'news'
    baseline=json.loads((HERE.parent/'meaning_protocol'/(corpus+'.json')).read_text())
    t=time.monotonic()
    models=[Bag(i) for i in [2,4,6]]
    rows=baseline[0]['positives']
    definite={i for i,_,_,kind in rows if kind in ('A','B','D')}
    weak={i for i,_,_,kind in rows if kind in ('C','D-short')}
    stats={m.bch.t:[] for m in models}
    kept=set()
    n=0
    count=0
    for i,lang,s,length in (russian(path) if corpus=='russian' else documents(path)):
        n+=1
        kept.add(i)
        seq=words(s)
        count+=len(seq)
        for m in models:
            record=m.raw(m.origin^m.bits(seq))
            if record:stats[m.bch.t].append([i,record.flips])
        if n%2500==0:print(n,round(time.monotonic()-t,1),flush=True)
    ref=baseline[0]['stats']['all']
    if (definite-kept or weak-kept or n!=ref['n'] or count!=ref['words'] or len(definite)!=ref['strong']
        or baseline[0]['key']!=KEYS[0].decode()):
        raise ValueError('different controls')
    together=definite|{i for records in stats.values() for i,_ in records}
    report=dict(n=n,words=count,positive=stats,old_definite=len(definite),union=len(together),
                union_wilson=wilson(len(together)/n,n),elapsed=round(time.monotonic()-t,3))
    print(report,flush=True)
    (HERE/('negative.json' if corpus=='russian' else 'news.json')).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]))
