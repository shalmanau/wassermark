"""Non-lexical word-order frequencies for a local research control.

One public UD Russian SynTagRus r2.17 *training* shard under CC BY-NC-SA 4.0.
See M5_PLAN.md for attribution and limits. No corpus content is emitted.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha1,sha256
import io
import json
from math import log
from pathlib import Path
import urllib.request

from .trees import Node

UPSTREAM="UniversalDependencies/UD_Russian-SynTagRus"
REV="6377522610550b696fcc70d39074d2ce03da0e7b"
FILE="ru_syntagrus-ud-train-a.conllu"
BLOB="ef6c935f8cf9cb81fb004bcb1de52d6aa229415d"
URL=f"https://raw.githubusercontent.com/{UPSTREAM}/{REV}/{FILE}"


def corpus(data):
    """Keep syntactic fields only. Skip multiword/empty nodes with non-integer ID."""
    parsed=[]
    for raw in io.BytesIO(data):
        if raw.startswith(b"#"):
            continue
        if not raw.strip():
            if parsed:
                yield parsed
            parsed=[]
            continue
        row=raw.decode().split("\t")
        if not row[0].isdecimal():
            continue
        if int(row[0])!=1+len(parsed):
            raise ValueError("non-contiguous UD sentence")
        parsed.append(Node("","",row[3],row[5],int(row[6])-1,row[7]))
    if parsed:
        yield parsed


def case(t):
    return next((v[5:] for v in t.feats.split("|") if v.startswith("Case=")),"_")


def events(tree):
    for i,node in enumerate(tree):
        j=node.head
        if j<0 or node.pos=="PUNCT":
            continue
        d=abs(i-j)
        distance="L" if i<j else "R"
        distance+=("1" if d==1 else "2" if d==2 else "3" if d<=4 else "4")
        rel=node.rel.split(":")[0]
        yield "A"+rel,"/".join(("A"+rel,tree[j].pos,node.pos,case(node))),distance
    a,b="^","^"
    for c in [t.pos for t in tree]+["$"]:
        yield "P"+b,"P"+b+"/"+a,c
        a,b=b,c


class Law:
    """Smoothed categorical orientation and POS-trigram costs."""
    def __init__(self):
        self.table={}
        self.sentences=self.tokens=0

    def add(self,tree):
        self.sentences+=1
        self.tokens+=len(tree)
        for coarse,fine,value in events(tree):
            for key in (coarse,fine):
                self.table.setdefault(key,Counter())[value]+=1

    def price(self,tree):
        # 17 UPOS and a single end marker, or eight signed distance bins.
        cost=0.
        for coarse,fine,value in events(tree):
            arc=coarse.startswith("A")
            u=self.table.get(coarse,{})
            v=self.table.get(fine,{})
            prior=(1+u.get(value,0))/((8 if arc else 18)+sum(u.values()))
            p=(v.get(value,0)+8*prior)/(sum(v.values())+8)
            cost-=(1. if arc else .25)*log(p)
        return cost

    def dump(self,path,digest):
        info=dict(rev=REV,file=FILE,blob=BLOB,sha256=digest,sentences=self.sentences,tokens=self.tokens)
        body=json.dumps(dict(info=info,table=self.table),sort_keys=True,separators=(",",":")).encode()
        path.write_bytes(gzip.compress(body,mtime=0))
        return info

    @classmethod
    def load(cls,path):
        obj=cls()
        data=json.loads(gzip.decompress(path.read_bytes()))
        info=data["info"]
        if (info["rev"],info["file"],info["blob"])!=(REV,FILE,BLOB):
            raise ValueError("wrong release")
        obj.sentences=info["sentences"]
        obj.tokens=info["tokens"]
        obj.table=data["table"]
        return obj,info


def fit(path):
    if path.exists():
        raise FileExistsError("reuse the aggregate or choose another output")
    with urllib.request.urlopen(URL,timeout=90) as f:
        # A single bounded in-memory copy, never written to disk.
        data=f.read(96*1024**2)
    hasher=sha1(f"blob {len(data)}\0".encode(),usedforsecurity=False)
    hasher.update(data)
    if hasher.hexdigest()!=BLOB:
        raise ValueError("UD source does not match pinned object")
    law=Law()
    for tree in corpus(data):
        law.add(tree)
    return law.dump(path,sha256(data).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    print(fit(p.parse_args().out))
