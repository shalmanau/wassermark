"""S19. Read relations, not the order of the clues in a classroom matching game.

The assumed input is an invented exercise in which the bijections are free
to vary. Do not change any facts in a real story. Counts and corrections are
defined on extracted edges, not on all possible edits of natural language.
See research/relation_payload/THEORY.md for the statistical model.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, gcd, inf, nextafter, prod
import re
import unicodedata

import numpy as np


ANIMALS = ("fox", "bear", "rabbit", "wolf", "owl", "panda", "tiger", "penguin",
           "squirrel", "elephant")
NAMES = ("Anna", "Boris", "Clara", "Daniel", "Emma", "Felix", "Julia", "Max",
         "Nina", "Oscar")
CITIES = ("London", "Dublin", "Paris", "Rome", "Madrid", "Lisbon", "Berlin",
          "Prague", "Vienna", "Athens")
MUSIC = ("guitar", "violin", "drum", "flute", "piano", "trumpet", "harp",
         "accordion", "saxophone", "cello")
COLORS = ("red", "blue", "yellow", "green", "white", "black", "orange", "pink",
          "purple", "brown")
ROLES = ("artist", "city", "instrument", "frame")
WIDTH = {8:4, 10:8}
Permutation = tuple[int, ...]
Assignment = tuple[Permutation, ...]
Column = frozenset[tuple[int,int]]
Edges = tuple[Column, ...]


def _profile(n):
    if type(n) is not int or n not in WIDTH:
        raise ValueError("the game needs 8 or 10 animals")
    return 3 if n == 8 else 4


def _start(length):
    return ((1 << (8*length))-1)//255


def count(n):
    _profile(n)
    return _start(WIDTH[n]+1)


def pack(value,n):
    _profile(n)
    if value is None:
        return 0
    if isinstance(value,str):
        value = value.encode("utf-8")
    if not isinstance(value,bytes) or not 1 <= len(value) <= WIDTH[n]:
        raise ValueError(f"use None for presence or 1 to {WIDTH[n]} bytes for data")
    return _start(len(value))+int.from_bytes(value,"big")


def unpack(index,n):
    if type(index) is not int or not 0 <= index < count(n):
        raise ValueError("unknown label")
    if index == 0:
        return None
    size = next(s for s in range(1,WIDTH[n]+1) if index < _start(s+1))
    return (index-_start(size)).to_bytes(size,"big")


@lru_cache(maxsize=16)
def _numbering(n,d):
    radix = factorial(n)//2
    size = radix**d
    step = (size*618033988749894848204586834)//10**27
    while gcd(step,size) != 1:
        step += 1
    return radix,size,step,pow(step,-1,size)


def unrank(n,rank):
    """The last two destinations are determined by even parity."""
    if n < 2 or not 0 <= rank < factorial(n)//2:
        raise ValueError("even-permutation rank out of range")
    pool = list(range(n))
    seq = []
    parity = 0
    for remaining in range(n-1,1,-1):
        j,rank = divmod(rank,factorial(remaining)//2)
        parity ^= j & 1
        seq.append(pool.pop(j))
    return tuple(seq+pool[::1-2*parity])


def rank(seq):
    """Return None for odd parity. Accept complete permutations only."""
    pool = list(range(len(seq)))
    result = parity = 0
    for x in seq:
        j = pool.index(x)
        pool.pop(j)
        parity ^= j & 1
        result += j*(factorial(len(pool))//2)
    return None if parity else result


def edges(assignment):
    return tuple(frozenset(enumerate(seq)) for seq in assignment)


def strict_choices(n,col):
    """List permutations at edge distance at most two, before the key."""
    if abs(len(col)-n)>2:
        return ()
    k = (n+len(col)-1)//2
    result = set()
    for part in combinations(sorted(col),k):
        lookup = dict(part)
        vals = set(lookup.values())
        if len(lookup)!=k or len(vals)!=k:
            continue
        missing = [i for i in range(n) if i not in lookup]
        for fill in permutations(sorted(set(range(n))-vals)):
            full = lookup | dict(zip(missing,fill,strict=True))
            result.add(tuple(full[i] for i in range(n)))
    assert len(result)<=2
    return tuple(sorted(result))


@dataclass(frozen=True)
class RelationRead:
    detected: bool
    data: bytes | None
    p: float
    reason: str
    animals: int
    volume: int
    cost: int | None

    @property
    def bits(self):
        return len(self.data or b"")*8

    @property
    def value(self):
        return int.from_bytes(self.data,"big") if self.data else None

    @property
    def utf8(self):
        if not self.data:
            return None
        try:
            return self.data.decode("utf-8")
        except UnicodeDecodeError:
            return None


class RelationGame:
    """The public integer seeds are for reproducibility. No secrecy claim."""

    def __init__(self,key):
        if type(key) is int and key>=0:
            entropy = [19,0,key]
        elif isinstance(key,bytes) and key:
            entropy = [19,1,len(key),*key]
        else:
            raise ValueError("use a nonnegative demonstration seed or a nonempty byte key")
        self._forward,self._inverse = {},{}
        for n in WIDTH:
            rng = np.random.default_rng([n,*entropy])
            self._forward[n] = tuple(tuple(map(int,rng.permutation(n))) for _ in range(_profile(n)))
            self._inverse[n] = tuple(tuple(a.index(i) for i in range(n)) for a in self._forward[n])

    def assignment(self,value=None,*,animals=10):
        n = animals
        d = _profile(n)
        radix,size,step,_ = _numbering(n,d)
        v = (pack(value,n)*step+size//17)%size
        result = []
        for perm in self._forward[n]:
            v,digit = divmod(v,radix)
            result.append(tuple(perm[i] for i in unrank(n,digit)))
        return tuple(result)

    def encode(self,value=None,*,animals=10):
        return render(self.assignment(value,animals=animals))

    def _index(self,n,assignment):
        radix,size,_,inv = _numbering(n,len(assignment))
        position = 0
        for seq,perm in reversed(tuple(zip(assignment,self._inverse[n],strict=True))):
            digit = rank(tuple(perm[i] for i in seq))
            if digit is None:
                return None
            position = position*radix+digit
        index = (position-size//17)*inv%size
        return index if index<count(n) else None

    def decode(self,text,*,alpha=.001,soft=False):
        n,graph = extract(text)
        if not n:
            return RelationRead(False,None,1.,"profile",0,0,None)
        return self.decode_edges(graph,animals=n,alpha=alpha,soft=soft)

    def decode_edges(self,graph,*,animals,alpha=.001,soft=False):
        """Graph diagnostics with known profile. Text users should call decode."""
        n = animals
        d = _profile(n)
        if len(graph)!=d or not 0<alpha<1:
            raise ValueError("wrong number of roles or invalid level")
        graph = tuple(frozenset(row) for row in graph)
        if any(not (0<=i<n and 0<=k<n) for col in graph for i,k in col):
            raise ValueError("edge outside the vocabulary")
        space = factorial(n)**d
        choices = [strict_choices(n,col) for col in graph]
        volume = prod(map(len,choices))
        cap = int(Fraction(str(alpha))*space/count(n))
        if volume>cap:
            return RelationRead(False,None,1.,"budget",n,volume,None)
        for word in product(*choices):
            index = self._index(n,word)
            if index is not None:
                return _accept(index,n,volume,0)
        if soft:
            return _extend(self,n,graph,cap)
        return RelationRead(False,None,1.,"outside",n,volume,None)


def _accept(index,n,volume,cost):
    data = unpack(index,n)
    fee = count(n)*volume/factorial(n)**_profile(n)
    return RelationRead(True,data,fee,"payload" if data else "presence",n,volume,cost)


def _article(word):
    return ("an " if word[0] in "aeiou" else "a ")+word


def render(assignment):
    """Original EN exercise with two streams of clues and one recoverable label."""
    n = len(assignment[0])
    if len(assignment)!=_profile(n) or any(sorted(col)!=list(range(n)) for col in assignment):
        raise ValueError("one complete matching per role is required")
    first = (
        "The first envelope came from {city}, where {name} had drawn {animal}.",
        "{name} sent a picture of the {a} from {city}.",
        "A postmark from {city} helped us identify the {a} as the work of {name}.",
        "The {a} was a gift from {name} in {city}.",
        "On the back of the {a} drawing, {name} had written a return address in {city}.",
        "We found the name {name} on the envelope from {city} that held the {a}.",
        "From {city}, {name} mailed a sketch of {animal}.",
        "{name} chose the {a} for the card from {city}.",
        "The portrait of the {a} arrived from {city}, signed by {name}.",
        "Our last letter was from {name} in {city} and contained a sketch of the {a}.",
    )
    second = (
        "In the first picture, the {a} is playing the {instrument}.",
        "The {a} looks quite proud of its {instrument}.",
        "Look for the {a} with the {instrument}.",
        "The {a} has brought {item} to the rehearsal.",
        "You can see the {a} trying out the {instrument}.",
        "The {a} is practising a solo on the {instrument}.",
        "Our {a} is ready to play the {instrument}.",
        "The {a} has decided to join in with {item}.",
    ) if n==8 else (
        "In the picture with the {c} frame, the {a} is playing the {instrument}.",
        "The {a} looks quite proud of its {instrument} in that {c} frame.",
        "We chose {border} for the {a} with the {instrument}.",
        "Inside the {c} border you can see the {a} trying out the {instrument}.",
        "The {a} has brought {item} to the rehearsal, and the frame is {c}.",
        "The {c} frame belongs to the {a} practising a solo on the {instrument}.",
        "Look for the {a} and its {instrument} in the picture framed in {c}.",
        "The {a} is ready to play the {instrument} in the drawing with {border}.",
        "There is {item} beside the {a} in the picture with the {c} frame.",
        "Finally, {border} sets off the picture of the {a} with the {instrument}.",
    )
    intro = ("The labels have fallen off the pictures at our library's animal orchestra exhibition. "
             "Each child sent one drawing from a different city. "
             "Every animal plays a different instrument. ")
    if n==10:
        intro += "Each frame is a different colour, too. "
    intro += "Can you help us put the labels back before the doors open?"
    left,right = [],[]
    for i in range(n):
        a = ANIMALS[i]
        name = NAMES[assignment[0][i]]
        city = CITIES[assignment[1][i]]
        left.append(first[i].format(name=name,city=city,animal=_article(a),a=a))
    order = (6,0,4,7,3,1,5,2) if n==8 else (6,0,9,4,8,7,1,5,2,3)
    for j,i in enumerate(order):
        a = ANIMALS[i]
        instrument = MUSIC[assignment[2][i]]
        c = COLORS[assignment[3][i]] if n==10 else ""
        right.append(second[j].format(a=a,instrument=instrument,item=_article(instrument),
                                      c=c,border=_article(c+" frame")))
    end = "Who drew the picture with the guitar, and which city did it come from?"
    if n==10:
        end += " What colour is its frame?"
    return "\n\n".join((intro," ".join(left),
                       "Here are the curator's notes from a walk around the room. "+" ".join(right),end))


def solution(assignment):
    """Return the answer to the exercise. Neither used nor stored by decode."""
    i = assignment[2].index(MUSIC.index("guitar"))
    out = [NAMES[assignment[0][i]],CITIES[assignment[1][i]]]
    if len(assignment)==4:
        out.append(COLORS[assignment[3][i]])
    return tuple(out)


# Fixed multilingual vocabulary. A token must resolve to one typed value.
_ALIASES = (
    (
        r"fox(?:es)?|fuchs\w*|füchs\w*|лис(?:а|ы|е|у|ой|ою|иц\w*|ичк\w*|ен\w*|ок|ам|ами|ах)?",
        r"bear(?:s)?|bär\w*|медвед\w*|медвеж\w*|мишка",
        r"rabbits?|hares?|bunn(?:y|ies)|kaninchen\w*|hasen?\w*|häschen\w*|кролик\w*|зай\w*|заяц",
        r"wol(?:f|ves)|wolf\w*|wölf\w*|волк\w*|волч\w*",
        r"owls?|eule\w*|сова|сов(?:ы|е|у|ой|ою|ен\w*|ам|ами|ах)",
        r"panda\w*|панд\w*",
        r"tiger\w*|тигр\w*",
        r"penguin\w*|pinguin\w*|пингвин\w*",
        r"squirrels?|eichhörnchen\w*|белк\w*|белоч\w*",
        r"elephant\w*|elefant\w*|слон\w*",
    ),
    (
        r"ann?as?|анн\w*|аня",
        r"boris|борис\w*",
        r"[ck]laras?|клар\w*",
        r"daniels?|дан(?:ие|иэ|ии|и)л\w*",
        r"emmas?|эмм\w*",
        r"felix|феликс\w*",
        r"julias?|julies?|юли\w*|джули\w*",
        r"max|макс\w*",
        r"ninas?|нин(?:а|ы|е|у|ой|ою)",
        r"os[ck]ars?|оскар\w*",
    ),
    (
        r"london\w*|лондон\w*",
        r"dublin\w*|дублин\w*",
        r"paris\w*|париж\w*",
        r"rome|rom|römisch\w*|рим\w*",
        r"madrid\w*|мадрид\w*",
        r"lisbon\w*|lissabon\w*|лисс?абон\w*",
        r"berlin\w*|берлин\w*",
        r"prague|prag\w*|праг\w*|пражск\w*",
        r"vienna|wien\w*|вен(?:а|ы|е|у|ой|ою|ск\w*)",
        r"athens|athen\w*|афин\w*",
    ),
    (
        r"guitar\w*|gitarr\w*|гитар\w*",
        r"violin(?:s|ist\w*)?|violine\w*|geig\w*|скрип\w*",
        r"drums?|drummers?|trommel\w*|schlagzeug\w*|барабан\w*|ударн\w*",
        r"flutes?|flöt\w*|флейт\w*",
        r"piano\w*|pianist\w*|klavier\w*|flügel|фортеп\w*|пиан\w*|роял\w*",
        r"trumpet\w*|trompet\w*|труб\w*",
        r"harps?|harfen?\w*|арф\w*",
        r"accordion\w*|squeezebox|akkordeon\w*|аккордеон\w*|гармон\w*|баян\w*",
        r"saxo?phon\w*|саксофон\w*",
        r"cello\w*|violoncell\w*|виолончел\w*",
    ),
    (
        r"red|rot(?:e|en|em|es|er)?|красн\w*",
        r"blue|blau\w*|син(?:е|и|я|ю)\w*|голуб\w*",
        r"yellow|gelb\w*|желт\w*",
        r"green|grün\w*|зелен\w*",
        r"white|weiss\w*|бел(?:ы|о(?!ч)|а|у|е)\w*",
        r"black|schwarz\w*|черн\w*",
        r"orange\w*|оранж\w*",
        r"pink\w*|rosa\w*|розов\w*",
        r"purple|violett\w*|lila\w*|purpur\w*|фиолет\w*|пурпур\w*|сиренев\w*",
        r"brown|braun\w*|коричнев\w*",
    ),
)
_PATTERNS = [(j,i,re.compile(p)) for j,row in enumerate(_ALIASES) for i,p in enumerate(row)]
_WEAK = frozenset((",","–","—",":","and","while","whereas","but","а","но","и","und","aber","während"))
_PART = re.compile(r"[\n\r.!?;…。！？]+")
_WORD = re.compile(r"[^\W\d_]+|[,–—:]")


@lru_cache(maxsize=16384)
def _entity(word):
    matches = [(j,i) for j,i,pattern in _PATTERNS if pattern.fullmatch(word)]
    return matches[0] if len(matches)==1 else None


def mentions(text):
    """Yield the animal and other recognized mentions in each sentence."""
    if not isinstance(text,str):
        raise TypeError("expected text")
    value = unicodedata.normalize("NFKC",text).casefold().replace("ё","е")
    for clause in _PART.split(value):
        animals,details = [],[]
        section = 0
        for pos,word in enumerate(_WORD.findall(clause)):
            if word in _WEAK:
                section += 1
                continue
            entity = _entity(word)
            if entity is not None:
                j,i = entity
                if j==0:
                    animals.append((section,pos,i))
                else:
                    details.append((section,pos,j-1,i))
        if animals or details:
            yield animals,details


def extract_graph(text):
    """Public nearest-mention edges before selecting a game size."""
    graph = [set() for _ in ROLES]
    for animals,details in mentions(text):
        if not animals:
            continue
        for block,pos,j,i in details:
            distances = [((abs(k-block),abs(p-pos)),a) for k,p,a in animals]
            best = min(distances)[0]
            choices = {a for dist,a in distances if dist==best}
            if len(choices)==1:
                graph[j].add((choices.pop(),i))

    return tuple(map(frozenset,graph))


def extract(text):
    """Use public nearest-mention rules only. No detector-guided parse."""
    graph = extract_graph(text)
    if len(graph[3])>=8:
        n = 10
    elif len(graph[3])<=2:
        n = 8
    else:
        return 0,()
    return n,tuple(frozenset((i,k) for i,k in col if i<n and k<n)
                   for col in graph[:_profile(n)])


def structural_cost(text):
    """Round up the strict profile's null cost. All inputs precede any key use.

    The positive shell of decode(..., soft=True) requires its own allocation.
    """
    n,graph = extract(text)
    if not n:
        return 0.
    volume = 1
    for col in graph:
        volume *= len(strict_choices(n,col))
        if not volume:
            return 0.
    return nextafter(count(n)*volume/factorial(n)**len(graph),inf)


class _Matching:
    """Permanent by subsets, plus a bounded decoder for the same cost."""

    def __init__(self,n,col):
        self.n,self.col = n,col
        self.rows = [[int((i,k) in col) for k in range(n)] for i in range(n)]
        size = 1<<n
        self.top = [0]*size
        state = [None]*size
        state[-1] = (1,)
        for mask in reversed(range(size-1)):
            i = mask.bit_count()
            counts = [0]*(n-i+1)
            for k,matched in enumerate(self.rows[i]):
                flag = 1<<k
                if mask&flag:
                    continue
                for degree,num in enumerate(state[mask|flag]):
                    counts[degree+matched] += num
            state[mask] = tuple(counts)
            self.top[mask] = max(k for k,v in enumerate(counts) if v)
        self.poly = state[0]
        self.prices = {}
        for k,num in enumerate(self.poly):
            if num:
                c = self.price(k)
                self.prices[c] = self.prices.get(c,0)+num

    def price(self,k):
        return max(0,self.n+len(self.col)-2*k-2)

    def visit(self,limit):
        def walk(mask,path,matches):
            if self.price(matches+self.top[mask])>limit:
                return
            if len(path)==self.n:
                yield self.price(matches),path
                return
            for k,matched in enumerate(self.rows[len(path)]):
                flag = 1<<k
                if not flag&mask:
                    yield from walk(mask|flag,path+(k,),matches+matched)
        return walk(0,(),0)


def _volumes(rows):
    counts = {0:1}
    for row in rows:
        nxt = {}
        for a,b in counts.items():
            for c,num in row.prices.items():
                nxt[a+c] = nxt.get(a+c,0)+b*num
        counts = nxt
    total,sizes = 0,{}
    for r in sorted(counts):
        total += counts[r]
        sizes[r] = total
    return sizes


def _extend(game,n,graph,cap):
    cols = [_Matching(n,col) for col in graph]
    volumes = _volumes(cols)
    available = {r:v for r,v in volumes.items() if v<=cap}
    if not available or max(available)==0:
        return RelationRead(False,None,1.,"outside",n,available.get(0,0),None)
    top = max(available)
    base = [min(col.prices) for col in cols]
    spare = top-sum(base)
    choices = [sorted(col.visit(low+spare)) for col,low in zip(cols,base,strict=True)]

    def walk(k,remaining,cost,selected):
        if k==len(cols):
            index = game._index(n,selected)
            if index is not None:
                yield cost,index
            return
        for price,seq in choices[k]:
            extra = price-base[k]
            if extra>remaining:
                break
            yield from walk(k+1,remaining-extra,cost+price,selected+(seq,))

    hits = sorted(walk(0,spare,0,()))
    if not hits:
        return RelationRead(False,None,1.,"outside",n,available[top],None)
    r,index = hits[0]
    if len(hits)>1 and hits[1][0]==r:
        return RelationRead(False,None,1.,"tie",n,available[r],r)
    return _accept(index,n,available[r],r)
