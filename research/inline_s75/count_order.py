"""S75-C. Count linear extensions with an inversion budget, no submitted text emitted."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from itertools import combinations
from pathlib import Path
import re
import resource
from time import process_time

from research.prose_model.trees import Node
from research.prose_variants.syntax import Syntax
from .morph import fragments,frozen_intervals
from .news import selection,save
from .order import blocks

TOKEN = re.compile(r"[а-яёА-ЯЁ]+(?:-[а-яёА-ЯЁ]+)*|[a-zA-Z]+|[0-9]+|[^\s]")
LEVELS = ("N","X","Y")


def polynomial(parents):
    """parents[j] holds the bit mask of all blocks that must precede j."""
    m = len(parents)
    if any((p<0 or p>=1<<j) for j,p in enumerate(parents)):
        raise ValueError("fixed pairs must be in source order")
    layer = {0:Counter({0:1})}
    for _ in range(m):
        nxt = {}
        for used,prior in layer.items():
            for j,req in enumerate(parents):
                if (used>>j)&1 or req&~used:
                    continue
                add = (used>>(j+1)).bit_count()
                dest = nxt.setdefault(used|(1<<j),Counter())
                for k,v in prior.items():
                    dest[k+add] += v
        layer = nxt
    return layer[(1<<m)-1]


def multiply(a,b):
    if b=={0:1}:
        return a
    z = Counter()
    for x,v in a.items():
        for y,w in b.items():
            z[x+y] += v*w
    return z


def limits(tree,seq,protected,level):
    def cover(b):
        return range(b.start,b.stop)
    safe = [not any(i in protected for i in cover(b)) for b in seq]
    fixed = [any(tree[i].pos in ("PROPN","NUM","VERB","AUX") or tree[i].text.isdecimal()
                 for i in cover(b)) for b in seq]
    prereq = [0]*len(seq)
    for i,j in combinations(range(len(seq)),2):
        roles = {seq[i].role,seq[j].role}
        free = safe[i] and safe[j] and not (fixed[i] and fixed[j])
        if level!="Y" and not roles.intersection({"advmod","obl"}):
            free = False
        if level=="N" and "pred" in roles:
            free = False
        if not free:
            prereq[j] |= 1<<i
    return prereq


def parse(pipe,tokens):
    from ufal.udpipe import ProcessingError
    e = ProcessingError()
    raw = pipe.process(" ".join(tokens),e)
    if e.occurred():
        raise ValueError("parse failed")
    out = []
    for line in raw.splitlines():
        if line.startswith('#') or not line:
            continue
        row = line.split("\t")
        assert int(row[0])==len(out)+1
        out.append(Node(row[1],row[2],row[3],row[5],int(row[6])-1,row[7]))
    assert [t.text for t in out]==tokens
    assert all(-1<=t.head<len(out) for t in out)
    return out


def describe(poly):
    values = [poly[t] for t in range(max(poly)+1)]
    def at(k):
        n = 0
        for i,v in enumerate(values):
            n += v
            if n>=k:
                return i
        return None
    return dict(total=sum(values),coeff=values,minimum={str(k):at(k) for k in (1300,7575,36800)})


def count(pipe,r):
    text = r["text"]
    intervals = frozen_intervals(text)
    totals = {m:Counter({0:1}) for m in LEVELS}
    start = n = peak = 0
    for line in fragments(text):
        tokens = list(TOKEN.finditer(line))
        tree = parse(pipe,[m.group() for m in tokens])
        protected = {j for j,t in enumerate(tokens)
                     if re.search("[a-zA-Z]",t.group())
                     or any(start+t.start()<b and start+t.end()>a for a,b in intervals)}
        start += len(line)
        consumed = set()
        for seq in blocks(tree):
            occupied = set(range(seq[0].start,seq[-1].stop))
            assert not occupied.intersection(consumed)
            consumed.update(occupied)
            n += 1
            peak = max(peak,len(seq))
            for mode in LEVELS:
                law = polynomial(limits(tree,seq,protected,mode))
                totals[mode] = multiply(totals[mode],law)
    assert start==len(text)
    data = {m:describe(totals[m]) for m in LEVELS}
    assert data["N"]["total"]<=data["X"]["total"]<=data["Y"]["total"]
    return dict(doc=r["id"],runs=n,peak=peak,**data)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("udpipe",type=Path)
    cli.add_argument("home",type=Path)
    args = cli.parse_args()
    start = process_time()
    owner = Syntax(args.udpipe)
    rows = [count(owner.pipe,r) for r in selection(args.home/"wikinews.jsonl")]
    for r in rows:
        print(r['doc'],r['runs'],r['peak'],[(r[m]['total'],list(r[m]["minimum"].values())) for m in LEVELS])
    save(args.home/"order_bounds.json",dict(cpu=round(process_time()-start,4),
         max_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,documents=rows))
