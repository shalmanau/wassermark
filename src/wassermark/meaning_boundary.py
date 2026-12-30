"""Preserve entire alternative spans while charging only changed boundary links."""
from __future__ import annotations

from bisect import bisect_left
from math import isfinite

from .meaning_frame import serialize
from .meaning_text import (Encoded, SEED, WIDTH, BITS, END_RE, _pieces, _Profile,
                           apply, valid_message, words)
from .meaning_select import Choice, capacity, select


def columns(profile, edits, width):
    p=profile.p
    mask=(1<<width)-1
    options=[]
    variants=[]
    for e in edits:
        if not isfinite(e.cost) or e.cost<0 or END_RE.search(e.text):
            continue
        d=profile.delta(e)
        if not d or not (d[2]&mask):
            continue
        a=d[0]
        b=bisect_left(p.ends,e.end)
        if p.groups[a]!=p.groups[b]:
            continue
        new=words(e.text)
        if not new:
            continue
        # Word 2*j+1 is always reserved, even when it stays the same.
        # An alternative cannot combine two versions of the same original.
        left=2*a+1
        right=2*b+2
        if new[0]!=p.tokens[a] and a and (
                not profile.protected or p.groups[a-1]==p.groups[a]):
            left-=1
        if new[-1]!=p.tokens[b] and b+1<len(p.tokens) and (
                not profile.protected or p.groups[b+1]==p.groups[b]):
            right+=1
        options.append(Choice(left,right,d[2]&mask,e.cost))
        variants.append(e)
    return options,variants


def bound(text, edits, *, key=SEED):
    """Count eligible non-overlapping edits with unchanged edge words."""
    choices,_=columns(_Profile(_pieces(text),False,key),edits,WIDTH)
    return capacity(choices)


def plan(text, message, edits, *, protect, key=SEED):
    from .meaning_protocol import read
    from .meaning_sparse import Found
    if not valid_message(message):
        return None
    p=_pieces(text)
    if not p.n:
        return None
    profile=_Profile(p,protect,key)
    value,size=serialize(message)
    width=profile.check+size
    if width>WIDTH or (protect and width>p.n*BITS):
        return None
    choices,variants=columns(profile,edits,width)
    if capacity(choices)+5<width:
        return None
    target=((value<<profile.check)^profile.value())&((1<<width)-1)
    pick=select(choices,target,width)
    if not pick:
        return None
    selected=tuple(sorted((variants[i] for i in pick),key=lambda e:e.start))
    marked=apply(text,selected)
    final=read(marked,key=key)
    if (not isinstance(final,Found) or final.message!=message or final.corrected
            or final.tentative or final.method!=('A' if protect else 'B')):
        return None
    return Encoded(marked,selected,protect,width)
