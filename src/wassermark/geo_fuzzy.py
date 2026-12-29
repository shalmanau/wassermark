"""S31-F. Read S29 through a public list of similar names.

No key participates in name matching. The public similarity is a deterministic
score, not a probability that a translator meant a particular physical place.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from fractions import Fraction
from itertools import combinations
from math import comb, inf, nextafter
import re

from . import cities as c


FOLD=str.maketrans(dict(zip("абвгдежзийклмнопрстуфхцчшщъыьэюя",
    ("a","b","v","g","d","e","zh","z","i","i","k","l","m","n","o","p","r","s","t",
     "u","f","h","ts","ch","sh","sh","","i","","e","iu","ia"),strict=True)))


def phonetic(word):
    """Fixed broad transliteration. Input is case-folded by c.normalize."""
    z=word.translate(FOLD)
    for a,b in (("shch","sh"),("sch","sh"),("tch","ch"),("kh","h"),("ph","f"),
                ("ck","k"),("qu","kv"),("ya","ia"),("yu","iu"),("ye","ie"),("yo","io"),
                ("zh","j"),("ch","Č"),("sh","Š"),("th","t"),("ei","ai")):
        z=z.replace(a,b)
    z=re.sub("c(?=[eiy])","s",z)
    z=z.translate(str.maketrans({"w":"v","x":"ks","y":"i","c":"k","q":"k"}))
    return re.sub(r"(.)\1+",r"\1",z)


def deletion_keys(word):
    """All deletions of <=1 letter, or <=2 when a 2-edit match can qualify."""
    out={word}
    for i in range(len(word)):
        part=word[:i]+word[i+1:]
        out.add(part)
        if len(word)>=5:
            out.update(part[:j]+part[j+1:] for j in range(i,len(part)))
    return out


def _distance(word,masks,other):
    """Unit-cost Levenshtein distance, Myers' bit-vector dynamic program."""
    n=len(word)
    if n==0:
        return len(other)
    pos,neg=-1,0
    d=n
    top=1<<(n-1)
    for t in other:
        m=masks.get(t,0)
        x=m|neg
        change=(((m&pos)+pos)^pos)|m
        add=neg|~(change|pos)
        sub=pos&change
        d+=int(bool(add&top))-int(bool(sub&top))
        add=(add<<1)|1
        pos=(sub<<1)|~(x|add)
        neg=add&x
    return d


def masks(word):
    symbols={}
    for i,t in enumerate(word):
        symbols[t]=symbols.get(t,0)|(1<<i)
    return symbols


@lru_cache(maxsize=1)
def index():
    # Only public dictionary entries, never memoize private query text.
    folded=defaultdict(set)
    for term,i in c.vocabulary()[1].items():
        folded[phonetic(term)].add(i)
    aliases=tuple((name,tuple(sorted(v))) for name,v in sorted(folded.items()))
    lookup=defaultdict(list)
    for i,(name,_) in enumerate(aliases):
        for k in deletion_keys(name):
            lookup[k].append(i)
    return aliases,dict(lookup),max(map(len,folded))


def similar(term,*,expand=True):
    aliases,lookup,limit=index()
    z=phonetic(term)
    n=len(z)
    if n>limit+2:
        return {}
    hits={}
    key=c.vocabulary()[1].get(term)
    if key is not None:
        hits[key]=32
    pat=masks(z)
    candidates=set()
    for k in deletion_keys(z) if expand else (z,):
        candidates.update(lookup.get(k,()))
    for j in candidates:
        other,items=aliases[j]
        length=max(n,len(other))
        if other==z:
            score=27
        elif expand and len(term)>=4 and length>=4 and abs(n-len(other))<=(2 if length>=7 else 1):
            d=_distance(z,pat,other)
            if d==1:
                score=16+min(8,length-4)
            elif d==2 and length>=7:
                score=8+min(8,length-7)
            else:
                continue
        else:
            continue
        for i in items:
            hits[i]=max(score,hits.get(i,0))
    return hits


def pool(terms,variant):
    votes={}
    for t in terms:
        scores=similar(t,expand=variant!="alias")
        if variant=="hard" and scores:
            max_score=max(scores.values())
            ids=[j for j,s in scores.items() if s==max_score]
            scores={ids[0]:max_score} if len(ids)==1 else {}
        for j,s in scores.items():
            votes[j]=max(s,votes.get(j,0))
    return votes


def candidate_groups(votes,mode):
    n,_,_,_=c.TABLES[mode]
    split=c.OFFSETS[mode]+n
    active=[j for j in votes if c.mode_of(j)==mode and votes[j]>0]
    active.sort(key=lambda i:(-votes[i],i))
    return ({i:votes[i] for i in [j for j in active if j<split][:24]},
            {i:votes[i] for i in [j for j in active if j>=split][:24]})


def pair_histogram(n,positive):
    """Integer histogram of score sums with exactly one or two positive votes."""
    if len(positive)>n or any(v<=0 for v in positive):
        raise ValueError("Invalid group of positive city scores")
    singles=Counter(map(int,positive))
    double=Counter()
    for a,m in singles.items():
        double[2*a]+=comb(m,2)
        for b,k in singles.items():
            if b>a:
                double[a+b]+=m*k
    return Counter({a:m*(n-len(positive)) for a,m in singles.items()}),double


def score_tail(n,s,north,south):
    """Number of pairs of pairs with total >=t and at least three supported cities."""
    x,y=pair_histogram(n,north)
    u,v=pair_histogram(s,south)
    freq=Counter()
    for left,right in ((x,v),(y,u),(y,v)):
        for a,w in left.items():
            for b,d in right.items():
                freq[a+b]+=w*d
    out=[0]*(max(freq,default=0)+2)
    for t in range(len(out)-2,-1,-1):
        out[t]=out[t+1]+freq[t]
    return out


def widths(exact):
    support=Counter(c.mode_of(i) for i in exact)
    order=support.most_common()
    if order and order[0][1]>=2 and (len(order)<2 or order[1][1]<order[0][1]):
        return (order[0][0],)
    return (0,1,2)


def options(reader,mode,votes,allocate):
    n,s,m,_=c.TABLES[mode]
    first,second=candidate_groups(votes,mode)
    allowed=first|second
    if len(allowed)<3 or not first or not second:
        return
    hist=score_tail(n,s,list(first.values()),list(second.values()))
    denominator=comb(n,2)*comb(s,2)
    locations={reader.inverse[i] for i in allowed}
    tried=set()
    for x,y in combinations(locations,2):
        slot=c.inverse_pair(mode,x,y)
        if slot is None or slot in tried:
            continue
        tried.add(slot)
        vals=[allowed.get(reader.key.order[i],0) for i in c.positions(mode,slot)]
        count=sum(bool(z) for z in vals)
        if count<3:
            continue
        price=Fraction(allocate*m*hist[sum(vals)],denominator)
        cost=min(1.,nextafter(float(price),inf))
        yield c.CityResult(True,8*mode,slot if mode else None,cost,"approximate",len(allowed),count)


class FuzzyReader:
    def __init__(self,reader,*,variant="weighted"):
        if not isinstance(reader,c.CityReader):
            raise TypeError("Expected CityReader")
        if variant not in ("weighted","hard","alias","base"):
            raise ValueError("Unknown spelling rule")
        self.base=reader
        self.variant=variant

    def detect(self,text,*,alpha=.001):
        if not 0<alpha<1:
            raise ValueError("Invalid level")
        exact=c.extract(text)
        if self.variant=="base" or c.public(exact) is not None:
            return self.base.read(exact,alpha=alpha)
        terms={t for t in c.TOKENS.findall(c.normalize(text)) if len(t)>=4}
        votes=pool(terms,self.variant)
        if self.variant=="hard":
            return self.base.read(votes,alpha=alpha)
        modes=widths(exact)
        accepted=[]
        for mode in modes:
            for candidate in options(self.base,mode,votes,len(modes)):
                if candidate.p<=alpha:
                    accepted.append(candidate)
        if len(accepted)==1:
            return accepted[0]
        return c.CityResult(False,0,None,1.,"ambiguous" if accepted else "outside",len(votes))
