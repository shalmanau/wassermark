"""Opt-in fixed-width profile for one Russian or Latin letter or digit.

No additional symbols in the carrier. The same compact projection is used
as in meaning_text, with different, disjoint low bits and weaker evidence.
Never report the result as a strong read.
"""
from __future__ import annotations

import string

from .meaning_text import (Encoded, SEED, _Profile, _decode, _options,
                           _pieces, apply)
from .meaning_select import capacity, select


RU=''.join(chr(i) for i in range(0x430,0x450))+'ё'
ALPHABET=string.digits+string.ascii_letters+RU+RU.upper()
assert len(set(ALPHABET))==len(ALPHABET)==128
WIDTH=14
CHECK=7
MODE=1
MASK=(1<<CHECK)-1


def supported(message):
    return isinstance(message,str) and len(message)==1 and message in ALPHABET


def short_value(value):
    """Return no result if the checksum prefix does not indicate this mode."""
    if value & MASK != MODE:return None
    return ALPHABET[(value >> CHECK)&MASK]


def tentative(text,*,key=SEED):
    """Read the short profile only if there is no stronger answer."""
    p=_pieces(text)
    if not p.n or _decode(p,key) is not None:return None
    return short_value(_Profile(p,False,key).value())


def write_short(text,message,edits,*,key=SEED):
    """Try this only as an explicit fallback after normal encoding failed."""
    if not supported(message):return None
    p=_pieces(text)
    if not p.n:return None
    pr=_Profile(p,False,key)
    opts,variants=_options(p,pr,edits,WIDTH)
    if capacity(opts)+5<WIDTH:return None
    value=MODE|(ALPHABET.index(message)<<CHECK)
    target=(value^pr.value())&((1<<WIDTH)-1)
    result=select(opts,target,WIDTH)
    if not result:return None
    chosen=tuple(sorted((variants[i] for i in result),key=lambda e:e.start))
    marked=apply(text,chosen)
    if tentative(marked,key=key)==message:
        return Encoded(marked,chosen,False,WIDTH)
    return None
