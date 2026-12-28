"""T3 frequency reader and sufficient guarantees for one lexical edit.

Neither a prompt nor the original text is needed. Bounds use the pinned Qwen
word boundaries. The replacement budget counts canonical BPE, including the
optional leading space. Guarantees cover the indicated one-sided reader only.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import math
import struct

from .clock_race import Classes, ClockRace
from .local_certificate import QWEN_SERIALIZED, SCALE, poisson_upper
from .wordcode import MIN_WORDS, words


@lru_cache(maxsize=16384)
def binomial_upper(n: int, hits: int, denominator: int) -> float:
    """Upper bound on P(Bin(n,1/d)>=hits), calculated with exact integers."""
    if hits <= 0:
        return 1.
    if n < hits or n > 4096 or denominator not in (2,5):
        raise ValueError('invalid count or unsupported rate')
    d = denominator
    full = d**n
    if hits <= n//2:
        mass = full - sum(math.comb(n,k)*(d-1)**(n-k) for k in range(hits))
    else:
        mass = sum(math.comb(n,k)*(d-1)**(n-k) for k in range(hits,n+1))
    value = mass/full
    a,b = value.as_integer_ratio()
    if a*full < mass*b:
        value = math.nextafter(value,math.inf)
    return value


class CountMark:
    """One event per observed occurrence. All candidate draws use the same tape."""
    def __init__(self, classes: Classes, key: bytes, denominator=5):
        if not isinstance(key,bytes) or len(key)!=32 or denominator not in (2,5):
            raise ValueError('expected 32-byte key and denominator 2 or 5')
        self.classes=classes
        self.key=key
        self.denom=denominator
        self.rate=1./denominator

    def indicator(self, code, index):
        # Exclude the last cell in the 1/5 case, so each residue has equal mass.
        trial=0
        while True:
            data=struct.pack('<QQ',index,trial)+code
            r=hashlib.blake2b(data,key=self.key,digest_size=8,person=b'T3.event').digest()
            x=int.from_bytes(r,'little')
            if self.denom==2 or x!=(1<<64)-1:
                return int(x%self.denom==0)
            trial+=1

    def detect(self,text):
        counts=self.classes.histogram(text)
        n=counts.total()
        hits=sum(self.indicator(c,k) for c,m in counts.items() for k in range(m))
        valid=len(words(text))>=MIN_WORDS and n>0
        return dict(n=n,hits=hits,p=binomial_upper(n,hits,self.denom) if valid else 1.)


def fisher_lower(race, c, k):
    """Fixed-point lower score for T1-F using the lower endpoint of the cell."""
    u=race.uniform(c,k)
    return math.floor(-math.log1p(-(u-2.**-53))*SCALE)


class Certificate:
    """Check all edited positions without guessing the new word."""
    def __init__(self,classes):
        self.classes=classes
        self.tok=classes.tok
        if hashlib.sha256(self.tok.to_str().encode()).hexdigest()!=QWEN_SERIALIZED:
            raise ValueError('unsupported tokenizer for word-level guarantees')

        @lru_cache(maxsize=32768)
        def block(piece):
            ids=self.tok.encode(piece,add_special_tokens=False).ids
            return tuple(c for t in ids if (c:=classes.code(t)))
        self.block=block

    def check(self, reader, text, budgets=(1,3,6)):
        if reader.classes is not self.classes:
            raise ValueError('different observation map')
        if not budgets or any(type(b)!=int or not 1<=b<=64 for b in budgets):
            raise ValueError('canonical BPE budget should be an integer in [1,64]')
        if isinstance(reader,CountMark):
            value=reader.indicator
            def null(n,s):
                return binomial_upper(n,s,reader.denom)
        elif isinstance(reader,ClockRace):
            def value(c,i):
                return fisher_lower(reader,c,i)
            null=poisson_upper
        else:
            raise TypeError('only CountMark and ClockRace are supported')
        tokens=words(text)
        nw=len(tokens)
        groups=[self.block((' ' if i else '')+w) for i,w in enumerate(tokens)]
        counts=Counter(c for group in groups for c in group)
        if counts!=self.classes.histogram(text):
            raise ValueError('unstable tokenization')
        n=counts.total()
        if n>4000:
            raise ValueError('document too long for this implementation')
        values={c:[value(c,k) for k in range(m)] for c,m in counts.items()}
        s=sum(map(sum,values.values()))
        def without(group):
            return n-len(group),s-sum(sum(values[c][-d:]) for c,d in Counter(group).items())

        def recompute(groups):
            hist=Counter(c for g in groups for c in g)
            return hist.total(),sum(value(c,k) for c,m in hist.items() for k in range(m))

        def tail(point,b=0,delta=0):
            count,score=point
            if count==0 or nw+delta<MIN_WORDS:
                return 1.
            return null(count+b,score)

        direct=(n,s)
        loss=[without(g) for g in groups]
        # n alone determines the null for a fixed minimum score. Holding n
        # fixed, only the smallest possible score is relevant to a worst case.
        def frontier(points):
            worst={}
            for count,score in points:
                worst[count]=min(worst.get(count,score),score)
            return list(worst.items())
        if not tokens:
            return dict(words=0,n=0,p=1.,deletion=1.,
                        replace={b:1. for b in budgets},insert={b:1. for b in budgets})
        initial_drop=recompute([self.block(tokens[1])]+groups[2:]) if nw>1 else (0,0)
        leading_space=recompute([self.block(' '+tokens[0])]+groups[1:])
        subs=frontier(loss)
        dels=frontier([initial_drop]+loss[1:])
        return dict(words=nw,n=n,p=tail(direct),
                    deletion=max(tail(x,delta=-1) for x in dels),
                    replace={b:max(tail(x,b) for x in subs) for b in budgets},
                    insert={b:max(tail(direct,b,1),tail(leading_space,b,1)) for b in budgets})
