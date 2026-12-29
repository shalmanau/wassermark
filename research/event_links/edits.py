"""Controlled fragmentation, omission and assignment inversions. No GPU."""
from collections import Counter
from itertools import chain, combinations
import json
from pathlib import Path
import numpy as np

from wassermark.event_code import EventKey
from wassermark.event_extra import Q, render, terms
from wassermark.event_links import LinkReader
from wassermark.event_text import EventText


def record(counts,method,hit,data,n):
    if hit.detected and hit.size==n and hit.data==data:
        state = "correct"
    elif hit.detected:
        state = "wrong"
    else:
        state = "refusal"
    counts[method+"_"+state] += 1
    if getattr(hit,"binding",None) == "conflicting_rows":
        counts[method+"_conflict"] += 1
    return state


def probe(counts,text,data,n,readers,*,swap=False):
    base,loose,linked=readers
    counts["n"] += 1
    record(counts,"s26b",base.detect(text),data,n)
    for name,reader in (("inventory",loose),("links",linked)):
        state=record(counts,name,reader.detect(text,standalone=True),data,n)
        record(counts,name+"_joint",reader.detect(text),data,n)
        assert state==("refusal" if name=="links" and swap else "correct")


def run():
    spread,exchange=Counter(),Counter()
    details={}
    for n in range(2,9):
        partial,swaps=Counter(),Counter()
        for seed in (753331,753337,753347):
            key = EventKey.demo(seed,q=Q)
            readers = EventText(key,version="insert"), LinkReader(key,links=False), LinkReader(key)
            for data in (None,bytes(n),b"\xff"*n):
                rows=readers[0].encode(data,n=n)
                for language in ("en","ru"):
                    flat=list(chain.from_iterable(terms(rows,language)))
                    for d in (0,1,2):
                        for missing in combinations(range(3*n),d):
                            words=[w for j,w in enumerate(flat) if j not in missing]*2
                            np.random.default_rng([753349,n,d,*missing]).shuffle(words)
                            probe(partial,".\n\n".join(words)+".",data,n,readers)
                    for i,j in combinations(range(n),2):
                        changed=[list(row) for row in rows]
                        changed[i][1],changed[j][1]=changed[j][1],changed[i][1]
                        probe(swaps,render(changed,language),data,n,readers,swap=True)
        details[n]=dict(spread=partial,swapped=swaps)
        spread.update(partial)
        exchange.update(swaps)
        print(n,partial["n"],swaps["n"],flush=True)
    return dict(spread=spread,swapped=exchange,by_size=details)


if __name__=="__main__":
    result=run()
    print(result["spread"],result["swapped"])
    Path(__file__).with_name("edits.json").write_text(json.dumps(result,indent=2)+"\n")
