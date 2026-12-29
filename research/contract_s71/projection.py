"""Truncated gaps, never written into cover text. No external model needed."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
from random import Random

from wassermark.wordcode import words
from research.phrase_s65.engine import rank
from research.phrase_s65.run import inputs, save
from research.phrase_s65.transfer import filtered

HERE=Path(__file__).parent
SEEDS=(7103,7109,7121)
HU=7*26+20
MODES={"letters":(676,100),"letters_tenth":(676,1000),"bytes":(65536,100),
       "mark":(1,100),"mark_tenth":(1,1000)}


@dataclass(frozen=True)
class Policy:
    name: str
    limit: int
    cap: int

    @lru_cache(maxsize=16384)
    def keep(self,word):
        if self.limit==-1:
            return hashlib.blake2b(word.encode(),person=b"S71.B").digest()[0]<128
        return not self.limit or len(word)<=self.limit

    def project(self,seq):
        """Symbols and counts of unchanged deletions, replacements, insertions."""
        result=[]
        gap=removed=outside=added=0
        for word in seq:
            if not self.keep(word):
                gap+=1
                outside+=1
                continue
            if gap>self.cap:
                removed+=gap
            if gap>=self.cap:
                added+=gap+1
            result.extend(["*"]*min(gap,self.cap))
            result.append(word)
            gap=0
        if gap>self.cap:
            removed+=gap
        if gap>=self.cap:
            added+=gap+1
        result.extend(["*"]*min(gap,self.cap))
        stable=(removed,outside,added) if self.limit else (0,0,0)
        return tuple(result),stable

    def reading(self,text,z,profile="letters"):
        m,f=MODES[profile]
        seq=words(text)
        if not seq:
            return None
        rep,_=self.project(seq)
        if not rep:
            return None
        position=(rank(" ".join(rep).encode())+z)%(m*f)
        return position if position<m else None


POLICIES={v.name:v for v in (
    Policy("A4",4,1),Policy("A3",3,1),Policy("A5",5,1),Policy("A4-0",4,0),
    Policy("A4-2",4,2),Policy("A4-inf",4,10**9),Policy("B",-1,1),Policy("full",0,1))}


def shift(seed,profile="letters"):
    m,f=MODES[profile]
    return Random(seed).randrange(m*f)


def grids():
    for idx,source,seq,edits in inputs():
        rows,_=filtered(seq,edits)
        yield idx,rows,len(words(source))//4


def upper(rows,cap,policy):
    """Minimum cost per projected sentence and truncated polynomial product."""
    counts=Counter({0:1})
    for row in rows:
        possible={}
        for v in row:
            word,_=policy.project(v.seq)
            possible[word]=min(v.edits,possible.get(word,v.edits))
        freq=Counter(possible.values())
        after=Counter()
        for a,x in counts.items():
            for b,y in freq.items():
                if a+b<=cap:
                    after[a+b]+=x*y
        counts=after
    return sum(counts.values())


def screen():
    docs=list(grids())
    report={}
    for name,p in POLICIES.items():
        values=[upper(rows,budget,p) for _,rows,budget in docs]
        max_joint=sum(min(k/67600,1) for k in values)/len(docs)
        eligible=name in ("B","full") or max_joint>=.25
        report[name]=dict(maximum=values,joint_bound=max_joint,eligible=eligible)
        print(name,values,round(max_joint,3),eligible)
    save(HERE/"upper.json",report)
    return report


if __name__=="__main__":
    screen()
