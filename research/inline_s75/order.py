"""Nonlexical relative order of whole syntactic arguments.

Training reads only numeric arcs, morphology and universal tags from a pinned
public training split. No vocabulary or examples are retained.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha1,sha256
from itertools import combinations
import json
from math import log
from pathlib import Path
import urllib.request

from research.prose_model.order import URL,BLOB,corpus


@dataclass(frozen=True)
class Block:
    start: int
    stop: int
    head: int
    features: tuple[str,...]

    @property
    def role(self):
        return self.features[0]

    @property
    def pos(self):
        return self.features[1]


def blocks(tree):
    children = [[] for _ in tree]
    for j,t in enumerate(tree):
        if t.head>=0:
            children[t.head].append(j)
    for v,pred in enumerate(tree):
        if not pred.finite or pred.pos not in {"VERB","AUX"}:
            continue
        nodes = [Block(v,v+1,v,("pred",pred.pos,"_","1","0"))]
        for j in children[v]:
            h = tree[j]
            if h.rel not in ("nsubj","obj","iobj","advmod","obl"):
                continue
            reach = {j}
            queue = [j]
            while queue:
                u = queue.pop()
                for z in children[u]:
                    if z not in reach:
                        queue.append(z)
                        reach.add(z)
            first, last = min(reach),max(reach)
            if last-first+1!=len(reach) or v in reach:
                continue
            span = tree[first:last+1]
            if any(t.finite or t.pos in {"PUNCT","PART","SCONJ","CCONJ","SYM","X"}
                   or any(f in t.feats for f in ("PronType=Rel","PronType=Int","Polarity=Neg"))
                   for t in span):
                continue
            case = next((f[5:] for f in h.feats.split("|") if f.startswith("Case=")),"_")
            features = (h.rel,h.pos,case,str(min(4,len(span))),str(int(any(t.pos=="ADP" for t in span))))
            nodes.append(Block(first,last+1,j,features))
        nodes.sort(key=lambda t:t.start)
        seq = []
        for b in nodes:
            if seq and seq[-1].stop!=b.start:
                if len(seq)>=2:
                    yield tuple(seq)
                seq = []
            seq.append(b)
        if len(seq)>=2:
            yield tuple(seq)


def levels(a,b):
    for k in (1,2,3,5):
        yield ("/".join(a.features[:k]),"/".join(b.features[:k]))


class Prior:
    def __init__(self):
        self.counts = Counter()

    def add(self,tree):
        for group in blocks(tree):
            for a,b in combinations(group,2):
                self.counts.update(levels(a,b))

    def probability(self,a,b):
        score = 0.5
        for strength,(x,y) in zip((4,12,12,12),levels(a,b),strict=True):
            left,right = self.counts[x,y],self.counts[y,x]
            score = (left+score*strength)/(left+right+strength)
        return score

    def dump(self,path):
        data = [[x,y,n] for (x,y),n in sorted(self.counts.items())]
        path.write_text(json.dumps(data,separators=(",",":"))+"\n")

    @classmethod
    def load(cls,path):
        out = cls()
        for x,y,n in json.loads(path.read_text()):
            out.counts[x,y] = n
        return out


def train(data,path):
    h = sha1(f"blob {len(data)}\0".encode(),usedforsecurity=False)
    h.update(data)
    if h.hexdigest()!=BLOB:
        raise ValueError("unexpected source revision")
    freq = Prior()
    held = []
    n = 0
    for i,tree in enumerate(corpus(data)):
        n += 1
        if i%10:
            freq.add(tree)
        else:
            for group in blocks(tree):
                held.extend(combinations(group,2))
    freq.dump(path)
    p = [freq.probability(a,b) for a,b in held]
    print(dict(sha256=sha256(data).hexdigest(),sentences=n,cells=len(freq.counts),
               held_pairs=len(p),mean_loss=-sum(log(x) for x in p)/len(p),
               majority=(sum(x>.5 for x in p)+.5*p.count(.5))/len(p),
               below_gate=sum(x<.08 for x in p)))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    g = cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--corpus",type=Path)
    g.add_argument("--download-ud",action="store_true")
    args = cli.parse_args()
    if args.corpus:
        data = args.corpus.read_bytes()
    else:
        with urllib.request.urlopen(URL,timeout=100) as stream:
            data = stream.read(96*1024**2)
    train(data,args.out)
