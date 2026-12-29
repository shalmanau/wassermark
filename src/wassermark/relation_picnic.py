"""S19b. A second game's vocabulary and a common text-only selector.

Only the winning domain is evaluated. Never select a theme by trying keys.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import comb, factorial, inf, nextafter
from functools import lru_cache
import re
import unicodedata

from . import relation_payload as source

OBJECTS = ("umbrella","apple","key","cup","ball","candle","scarf","bottle","book","basket")
_FORMS = tuple(map(re.compile,(
    r"umbrellas?|parasols?|(?:regen|sonnen)?schirm(?:e|en|s)?|зонт(?:ик)?\w*",
    r"apples?|[aä]pfel\w*|яблок\w*|яблочк\w*",
    r"keys?|schlüssel\w*|ключ(?:и|ик\w*|ом|а|ей|ам|у|е|ами|ах)?",
    r"cups?|mugs?|tasse\w*|becher\w*|чаш(?:к|ек)\w*|круж(?:к|ек)\w*",
    r"balls?|spielball\w*|ball(?:s|es)?|bälle\w*|мяч\w*|шар(?:ик\w*|ом|е|а|ы|у|ами|ов)?",
    r"candles?|kerze\w*|свеч\w*",
    r"scar(?:f|ves)|schal(?:s|e|en)?|шарф\w*",
    r"bottles?|flasche\w*|бутыл\w*",
    r"books?|buch(?:s|es)?|bücher\w*|книг\w*|книж\w*",
    r"baskets?|korb(?:s|es)?|körb\w*|корзин\w*",
)))


@lru_cache(maxsize=16384)
def _word(token):
    existing = source._entity(token)
    if existing is not None:
        return "zzplain" if existing[0]==3 else token
    choices = [i for i,p in enumerate(_FORMS) if p.fullmatch(token)]
    return source.MUSIC[choices[0]] if len(choices)==1 else token


def recode(text):
    """Change one public set of aliases. Keep token positions and boundaries."""
    normalized = unicodedata.normalize("NFKC",text).casefold().replace("ё","е")
    return source._WORD.sub(lambda match:_word(match.group(0)),normalized)


def choose(text):
    other = recode(text)
    a = len(source.extract_graph(text)[2])
    b = len(source.extract_graph(other)[2])
    if a==b:
        return None,None
    return ("concert",text) if a>b else ("picnic",other)


def joint_cost(text):
    """Conservative price at an unmarked, fixed input, without using any key."""
    _,selected = choose(text)
    return 0. if selected is None else source.structural_cost(selected)


def render_picnic(assignment):
    n = len(assignment[0])
    _,envelopes,_,_ = source.render(assignment).split("\n\n")
    intro = ("The labels have fallen off the pictures at our library's animal picnic exhibition. "
             "Each child sent one drawing from a different city. "
             "Every animal has brought a different object to the picnic. ")
    if n==10:
        intro += "Each frame is a different colour, too. "
    intro += "Can you help us put the labels back before the doors open?"
    scenes = (
        "In the first picture, the {a} is looking at the {o}.",
        "The {a} looks quite proud of its {o}.",
        "Look for the {a} with the {o}.",
        "The {a} has brought {item} to the picnic.",
        "You can see the {a} examining the {o}.",
        "The {a} has put the {o} on the grass.",
        "Our {a} is sitting next to the {o}.",
        "The {a} has decided to bring {item} along.",
    ) if n==8 else (
        "In the picture with the {c} frame, the {a} is looking at the {o}.",
        "The {a} looks quite proud of its {o} in that {c} frame.",
        "We chose {border} for the {a} with the {o}.",
        "Inside the {c} border you can see the {a} examining the {o}.",
        "The {a} has brought {item} to the picnic, and the frame is {c}.",
        "The {c} frame belongs to the {a} sitting next to the {o}.",
        "Look for the {a} and its {o} in the picture framed in {c}.",
        "The {a} is guarding the {o} in the drawing with {border}.",
        "There is {item} beside the {a} in the picture with the {c} frame.",
        "Finally, {border} sets off the picture of the {a} with the {o}.",
    )
    order = (6,0,4,7,3,1,5,2) if n==8 else (6,0,9,4,8,7,1,5,2,3)
    right = []
    for j,i in enumerate(order):
        a = source.ANIMALS[i]
        o = OBJECTS[assignment[2][i]]
        c = source.COLORS[assignment[3][i]] if n==10 else ""
        right.append(scenes[j].format(a=a,o=o,item=source._article(o),c=c,
                                      border=source._article(c+" frame")))
    end = "Who drew the picture with the umbrella, and which city did it come from?"
    if n==10:
        end += " What colour is its frame?"
    notes = "Here are the curator's notes from a walk around the room. "+" ".join(right)
    return "\n\n".join((intro,envelopes,notes,end))


class JointGame(source.RelationGame):
    """Same key and data mapping. The theme is never supplied at decoding."""

    def encode(self,value=None,*,animals=10,theme="picnic"):
        if theme=="concert":
            return super().encode(value,animals=animals)
        if theme=="picnic":
            return render_picnic(self.assignment(value,animals=animals))
        raise ValueError("the available themes are concert and picnic")

    def decode(self,text,*,alpha=.001,soft=False):
        _,selected = choose(text)
        if selected is None:
            return source.RelationRead(False,None,1.,"theme",0,0,None)
        return super().decode(selected,alpha=alpha,soft=soft)

# S19d. Separate the public routing decision from testing a single chosen key.
# Actual acceptance can be smaller than the union bound if balls overlap.


@lru_cache(maxsize=24)
def _partial(n,k):
    """Distribution of agreement with k known, disjoint edges."""
    prices = {}
    for j in range(k+1):
        ways = sum((-1)**(t-j)*comb(t,j)*comb(k,t)*factorial(n-t)
                   for t in range(j,k+1))
        cost = max(0,n+k-2*j-2)
        if ways:
            prices[cost] = prices.get(cost,0)+ways
    return tuple(sorted(prices.items()))


def _is_partial(col):
    return len(col)==len({i for i,_ in col})==len({v for _,v in col})


@lru_cache(maxsize=128)
def _simple_sizes(n,shape):
    exact = {0:1}
    for size in shape:
        counts = {}
        for a,b in exact.items():
            for c,t in _partial(n,size):
                counts[a+c] = counts.get(a+c,0)+b*t
        exact = counts
    total,sizes = 0,[]
    for distance in sorted(exact):
        total += exact[distance]
        sizes.append((distance,total))
    return tuple(sizes)


def _cost_up(top,bottom):
    val = top/bottom
    a,b = val.as_integer_ratio()
    return val if a*bottom>=top*b else nextafter(val,inf)


@dataclass(frozen=True)
class Search:
    """Pre-key price for ONE expanded relation search at the stated alpha.

    Use cost in a union allocation even if decode later refuses. A zero cost
    means that the test cannot return any data. An exact tie in theme selection
    never tests either theme. See research/relation_picnic/BUDGET_PLAN.md.
    """
    theme: str | None
    animals: int
    alpha: float
    graph: source.Edges
    cap: int
    radius: int | None
    volume: int
    numerator: int
    denominator: int
    cost: float
    complete: bool

    def decode(self,game):
        """Decode the same public observation. Use RelationGame or JointGame."""
        if self.theme is None:
            return source.RelationRead(False,None,1.,"theme",0,0,None)
        if not self.animals:
            return source.RelationRead(False,None,1.,"profile",0,0,None)
        if self.complete and self.radius in (0,2,4):
            return _complete(self,game)
        return game.decode_edges(self.graph,animals=self.animals,alpha=self.alpha,soft=True)


def public_search(text,alpha=.001):
    """Choose one vocabulary, then price the largest admissible search before the key."""
    if not 0<alpha<1:
        raise ValueError("alpha must be between zero and one")
    theme,selected = choose(text)
    n,graph = source.extract(selected) if selected is not None else (0,())
    if not n:
        return Search(theme,0,alpha,(),0,None,0,0,1,0.,False)
    space = factorial(n)**len(graph)
    labels = source.count(n)
    cap = int(Fraction(str(alpha))*space/labels)
    partial = all(_is_partial(col) for col in graph)
    complete = partial and all(len(col)==n for col in graph)
    if partial:
        sizes = _simple_sizes(n,tuple(sorted(map(len,graph))))
    else:
        sizes = source._volumes([source._Matching(n,c) for c in graph]).items()
    radius,volume = None,0
    for t,v in sizes:
        if v>cap:
            break
        radius,volume = t,v
    top = volume*labels
    return Search(theme,n,alpha,graph,cap,radius,volume,top,space,_cost_up(top,space),complete)


def soft_cost(text,alpha=.001):
    """Upward-rounded public cost, including every enabled shell of the chosen theme."""
    return public_search(text,alpha).cost


def _changed_digits(p,multiplier,modulus,cycle):
    seq = list(p)
    for indices in combinations(range(len(p)),cycle):
        for direction in range(1,cycle):
            for i,j in enumerate(indices):
                seq[j] = p[indices[(i+direction)%cycle]]
            yield (source.rank(seq)*multiplier)%modulus
        for j in indices:
            seq[j] = p[j]


def _complete(search,game):
    """Exact shortcut for complete assignments and shells of distance <= 4."""
    n,d = search.animals,len(search.graph)
    b,size,_,inv = source._numbering(n,d)
    goal = source.count(n)
    mult = [pow(b,j,size)*inv%size for j in range(d)]
    internal = [tuple(back[x] for _,x in sorted(col))
                for back,col in zip(game._inverse[n],search.graph,strict=True)]
    ranks = [source.rank(s) for s in internal]
    odd = [j for j,t in enumerate(ranks) if t is None]
    constant = (-(size//17)*inv+sum(t*m for t,m in zip(ranks,mult,strict=True)
                                 if t is not None))%size
    if not odd and constant<goal:
        return source._accept(constant,n,1,0)
    if search.radius==0 or len(odd)>2 or 2*len(odd)>search.radius:
        return source.RelationRead(False,None,1.,"outside",n,search.volume,None)
    if odd:
        tier = 2*len(odd)
        changes = [_changed_digits(internal[j],mult[j],size,2) for j in odd]
        candidates = ((constant+sum(xs))%size for xs in product(*changes))
    elif search.radius==4:
        tier = 4
        candidates = ((constant-ranks[j]*mult[j]+value)%size for j in range(d)
                      for value in _changed_digits(internal[j],mult[j],size,3))
    else:
        return source.RelationRead(False,None,1.,"outside",n,search.volume,None)
    volume = dict(_simple_sizes(n,(n,)*d))[tier]
    first = None
    for index in candidates:
        if index>=goal:
            continue
        if first is not None:
            return source.RelationRead(False,None,1.,"tie",n,volume,tier)
        first = index
    if first is None:
        return source.RelationRead(False,None,1.,"outside",n,search.volume,None)
    return source._accept(first,n,volume,tier)
