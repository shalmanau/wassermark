"""A blind sparse projection. Word identities come from a fitted coverage model.

The vocabulary identifies positions worth measuring, never pairs of substitutes.
No names, reference documents, model calls, identifiers or message stores.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from importlib.resources import files

from .meaning_frame import serialize,deserialize
from .meaning_text import (Encoded,SEED,WIDTH,_Profile,_digest,_polynomial_product,
                           _pieces,_options,_decode,apply,valid_message)
from .meaning_select import capacity,select
from .meaning_short import supported,short_value

ANCHORS=frozenset(json.loads(files(__package__).joinpath('meaning_anchors.json').read_bytes()))
PRE=9
CHECK=16
MIN_EVENTS=3


@dataclass(frozen=True)
class Found:
    message: str
    method: str
    corrected: bool=False

    @property
    def tentative(self):
        return self.method in ('C','D-short')


@dataclass(frozen=True)
class SparseEncoded(Encoded):
    tentative: bool=False


class Projection(_Profile):
    """Reuse the local transition algebra, but assign no influence to most pairs."""
    def __init__(self,p,key):
        super().__init__(p,True,key+b'/sparse/v1')
        self.check=CHECK
        self.offset=_digest(self.key,b'offset')

    def _links(self,left,seq,right):
        value=0
        for word in (*seq,right):
            if not left or not word or left in ANCHORS or word in ANCHORS:
                value^=_digest(self.key,b'pair:'+left.encode()+b'\0'+word.encode())
            left=word
        return value

    def _symbol(self,i,v):
        # Linear over F2. An odd constant makes the map invertible after
        # truncation to any number of low bits. No correction is inferred.
        col=_digest(self.key,b'id:'+i.to_bytes(4,'little'))&0xffffffff
        return _polynomial_product(v,col|1)&((1<<WIDTH)-1)

    def read(self):
        if sum(t in ANCHORS for t in self.p.tokens)<MIN_EVENTS:return None
        value=self.value()
        if value & ((1<<PRE)-1):return None
        message=deserialize(value>>PRE,WIDTH-PRE)
        if not message or not valid_message(message):return None
        _,size=serialize(message)
        if not ((value>>(PRE+size)) & ((1<<(CHECK-PRE))-1)):
            return Found(message,'D')
        if supported(message):
            return Found(message,'D-short')
        return None


def read_all(text,*,key=SEED):
    """Strong and tentative results are distinct, including on an unmarked text."""
    p=_pieces(text)
    if not p.n:return None
    ordinary=_decode(p,key)
    if ordinary:
        return Found(ordinary.message,'A' if ordinary.protected else 'B',ordinary.corrected)
    return read_secondary(p,key)


def read_secondary(p,key):
    """Only call this after the higher-priority checks have failed."""
    d=Projection(p,key).read()
    if d and not d.tentative:return d
    from .meaning_literal import extract, protected_extract
    record=protected_extract(_Profile(p,True,key))
    if record is not None:
        return Found(record[0],'G',record[1])
    value=_Profile(p,False,key).value()
    message=extract(value)
    if message is not None:return Found(message,'F')
    from .meaning_skeleton import Skeleton, parse
    reduced=Skeleton(p,key).value()
    loose=parse(reduced)
    if loose is not None:return Found(loose,'H')
    # Legacy strong readings always win over the extra 32-bit representations.
    from .meaning_literal import flexible_read
    from .meaning_junction import Junction, eligible
    if eligible(len(p.tokens),44):
        msg=flexible_read(value)
        if msg is not None:return Found(msg,'F')
    if eligible(len(p.tokens), 14):
        from .meaning_junction import frame as jframe, parse as jparse
        from .meaning_alphabets import frame as compact, parse as unpack

        joint = Junction(p, key).value()
        msg = jparse(joint)
        if msg and eligible(len(p.tokens), jframe(msg)[1]):
            return Found(msg, 'J')
        # All prior confirmed readings have priority. Test both alphabet
        # records on these same two projections without repeating the work.
        for mode, bits in (('K', value), ('L', joint)):
            msg = unpack(bits)
            if msg and eligible(len(p.tokens), compact(msg)[1]):
                return Found(msg, mode)
    c=short_value(value)
    if c is not None:
        return Found(c,'C')
    return d


def write_sparse(text,message,edits,*,short=False,key=SEED):
    if not valid_message(message) or (short and not supported(message)):return None
    p=_pieces(text)
    if not p.n:return None
    pr=Projection(p,key)
    value,size=serialize(message)
    width=size+(PRE if short else CHECK)
    if width>WIDTH:return None
    opts,variants=_options(p,pr,edits,width)
    if capacity(opts)+5<width:return None
    target=((value<<PRE)^pr.value())&((1<<width)-1)
    result=select(opts,target,width)
    if not result:return None
    chosen=tuple(sorted((variants[i] for i in result),key=lambda e:e.start))
    marked=apply(text,chosen)
    got=read_all(marked,key=key)
    if (got and got.message==message and got.method in ('D','D-short')
            and (short or not got.tentative)):
        return SparseEncoded(marked,chosen,False,width,got.tentative)
    return None
