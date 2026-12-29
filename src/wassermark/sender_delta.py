"""S21a2. Exact one-word deletion checks by changed local events only."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math

import numpy as np
from scipy.special import gammaincc

from .local_certificate import QWEN_SERIALIZED
from .prose_payload import ProseResult, select
from .sender_check import SenderCheck
from .walsh_clock import Decoding, PARITY, WEIGHTS, decide, scores
from .wordcode import MIN_WORDS

TABLE = bytes(int(x) for x in WEIGHTS)+bytes(224)
BYTE = np.arange(256, dtype=np.uint16)
ALPHABET = np.arange(32, dtype=np.uint8)


def _codes(labels):
    out = np.zeros((len(labels),256), dtype=np.uint8)
    for j in range(5):
        out |= PARITY[labels[:,j,None] & BYTE] << j
    return out


def event_weights(symbols, labels, bits):
    """Integer score of every message at each event. No 2**16 parity loop."""
    if bits not in (8,16) or labels.shape != (len(symbols),5):
        raise ValueError("invalid event table")
    if len(symbols) and (symbols.min()<0 or symbols.max()>=32 or
                         labels.min()<0 or labels.max()>=1<<bits):
        raise ValueError("invalid symbol or mask")
    lo = _codes(labels) ^ symbols.astype(np.uint8)[:,None]
    if bits==8:
        return np.frombuffer(lo.tobytes().translate(TABLE),dtype=np.uint8).reshape(-1,256)
    hi = _codes(labels >> 8)
    # A row has at most 32 different 256-byte blocks. Form them once, then
    # concatenate the ones selected by the upper byte in natural binary order.
    lookup = np.bitwise_xor(lo[:,None,:],ALPHABET[:,None])
    raw = lookup.tobytes().translate(TABLE)
    table = np.frombuffer(raw,dtype=np.uint8).reshape(-1,32,256)
    return table[np.arange(len(hi))[:,None],hi].reshape(-1,65536)


def changed(row, first):
    """The original events are numbered in [0, first), in arrival order."""
    missing = np.ones(first, dtype=bool)
    missing[row[row<first]] = False
    return np.flatnonzero(missing), row[row>=first]


def _pinned(loc):
    serialize = getattr(loc.tok,"to_str",None)
    return serialize is not None and hashlib.sha256(serialize().encode()).hexdigest()==QWEN_SERIALIZED


class FastSenderCheck(SenderCheck):
    """Same decision as SenderCheck. Keep the instance warm across local calls.

    The cache budget covers the two dense uint8 tables, not intermediate arrays
    or model weights. A general reader can still be used with a different
    tokenizer, in which case every modified string is re-encoded in full.
    """
    def __init__(self, reader, *, cache_bytes=96*1024*1024, verify=False):
        super().__init__(reader)
        if type(cache_bytes) is not int or cache_bytes<0:
            raise ValueError("invalid cache budget")
        self.cache_bytes = cache_bytes
        self.pinned = _pinned(self.prose.local)
        self.verify = verify

    def _index(self, text, terms):
        if not self.pinned:
            return super()._index(text, terms)
        loc = self.prose.local
        parts = [loc.tok.encode((" " if i else "")+t, add_special_tokens=False).ids
                 for i,t in enumerate(terms)]
        ids = [t for part in parts for t in part]
        if not all(parts) or loc.ids(text)!=ids:
            raise ValueError("word boundaries are not independent")
        if len(ids)>4096:
            raise ValueError("response too long")
        addresses = loc.addresses(ids)
        events = {e:i for i,e in enumerate(zip(addresses,ids,strict=True))}
        if len(events)!=len(ids):
            raise ArithmeticError("non-unique original event")
        original = np.arange(len(ids), dtype=np.intp)
        columns = defaultdict(list)
        for j,c in enumerate(ids[:-1]):
            columns[c].append(j+1)
        # Its new first word has no preceding space, so encode that deletion.
        after = loc.ids(" ".join(terms[1:]))
        if not after or len(after)>4096:
            raise ValueError("unexpected first deletion")
        fresh = [events.setdefault((a,t),len(events))
                 for a,t in zip(loc.addresses(after),after,strict=True)]
        rows = [original, np.array(fresh,dtype=np.intp)]
        left = len(parts[0])
        for piece in parts[1:]:
            right = left+len(piece)
            row = np.concatenate((original[:left],original[right:]))
            if right<len(ids):
                e = addresses[left],ids[right]
                row[left] = events.setdefault(e,len(events))
                for c,dropped in Counter(piece).items():
                    for j in columns[c]:
                        if j>right:
                            a = c,addresses[j][1]-dropped
                            row[j-len(piece)] = events.setdefault((a,ids[j]),len(events))
            rows.append(row)
            left = right
        if self.verify:
            idx, reference = super()._index(text,terms)
            codes = list(idx)
            own = list(events)
            for a,b in zip(rows, reference, strict=True):
                if [own[i] for i in a]!=[codes[i] for i in b]:
                    raise ArithmeticError("non-equivalent event sequence")
        return events, rows

    def _values(self, rows, gains, tables, count):
        if len(gains)*(65536+256)>self.cache_bytes:
            yield from super()._values(rows,gains,tables,count)
            return
        dense = {b:event_weights(symbols,labels,b) for b,(symbols,labels) in tables.items()}
        first = len(rows[0])
        dtype = np.uint16 if max(map(len,rows))*int(WEIGHTS.max())<65536 else np.uint32
        initial = {b:array[:first].sum(axis=0,dtype=dtype) for b,array in dense.items()}
        for i,row in enumerate(rows):
            n, count_i = len(row), count-int(i!=0)
            if count_i<MIN_WORDS:
                yield ProseResult(False,0,None,1.,"short")
                continue
            remove, add = changed(row,first)
            total = math.fsum(gains[row])
            candidates = {0:Decoding(0,float(gammaincc(n,total)),1,n,n)}
            for b,d in dense.items():
                v = initial[b].copy()
                for r in remove:
                    v -= d[r]
                for r in add:
                    v += d[r]
                if self.verify:
                    symbols,labels = tables[b]
                    if not np.array_equal(v,scores(symbols[row],labels[row],b)):
                        raise ArithmeticError("score vector differs from reference")
                candidates[b] = decide(v,units=n,types=n,count_words=count_i,
                                       score_law=self.prose.score_law)
            yield select(candidates,alpha=.01)
