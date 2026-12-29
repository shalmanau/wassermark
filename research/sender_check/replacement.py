"""S21b. Sufficient conditions for one word substitution in the S5-L0 profile.

Bounds are simultaneous over positions, replacement BPE lengths and the
competing message space. Only aggregate decisions leave the scoring script.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, localcontext
from functools import lru_cache
import math

import numpy as np

from wassermark.local_certificate import LocalCertificate, SCALE, poisson_upper
from wassermark.prose_payload import ProsePayload
from wassermark.score_powers import PowerLaw
from wassermark.sender_check import _require
from wassermark.sender_delta import event_weights, changed
from wassermark.walsh_clock import WEIGHTS, LAW
from wassermark.walsh_local import cell, WalshLocal
from wassermark.wordcode import MIN_WORDS, words

CAP = int(max(WEIGHTS))
LEVELS = (.001, .01)
GAMMA = math.ceil(53*math.log(2)*SCALE)+1
BOUND = PowerLaw(WEIGHTS)
SENTINEL = -10_000_000


@dataclass
class Envelope:
    units: np.ndarray
    low: np.ndarray
    high: dict[int,np.ndarray]


@dataclass
class Packet:
    """Every array of bounds is indexed by (word, exact new BPE length minus 1)."""
    broad: Envelope
    groups: Envelope
    fresh: Envelope
    ids: list
    starts: np.ndarray
    ends: np.ndarray


def partition(race, text, k):
    terms = words(text)
    if not MIN_WORDS <= len(terms) or type(k) is not int or not 1<=k<=6:
        raise ValueError("unsupported lexical profile")
    pieces = [race.tok.encode((" " if i else "")+t,add_special_tokens=False).ids
              for i,t in enumerate(terms)]
    ids = [t for part in pieces for t in part]
    if not all(pieces) or not ids or race.ids(text)!=ids or len(ids)+k>512:
        raise ValueError("long text or unexpected word boundaries")
    bounds = np.r_[0,np.cumsum(list(map(len,pieces)))]
    return ids,bounds[:-1],bounds[1:]


class _Cost(LocalCertificate):
    """Reuse the B7 recurrence, independently of the shape of the local cost."""
    def __init__(self, race, encoder=None, complement=False):
        self.race = race
        self.encoder = encoder
        self.complement = complement

    def _value(self, previous, count, token):
        if self.encoder is None:
            v = super()._value(previous,count,token)
            return GAMMA-v-1 if self.complement else v
        u = self.encoder.uniform(cell((int(previous),int(count)),int(token)),0)
        return int(WEIGHTS[int(u*32)])


@lru_cache(maxsize=16384)
def poisson_lower(n, units):
    """Outward lower bound for Q(n,(units+1)/2**26)."""
    if units<0 or n<=0:
        raise ValueError("invalid argument")
    with localcontext() as ctx:
        ctx.prec = 48
        ctx.rounding = ROUND_FLOOR
        x = Decimal(int(units)+1)/Decimal(SCALE)
        v = Decimal(1)
        for k in range(n-1,0,-1):
            v = 1+x*v/k
        p = v*((-x).exp().next_minus())
        return max(0.,math.nextafter(float(p),-math.inf))


@lru_cache(maxsize=65536)
def upper(n, s, b):
    if b==0:
        return min(1.,poisson_upper(n,s)*(1.+1.e-9)+1.e-200)
    conservative = BOUND.sf(n,s)*(1.+1.e-6)+1.e-24
    return min(1.,(1<<b)*max(LAW.sf(n,s),conservative))


@lru_cache(maxsize=65536)
def lower(n, s, b):
    if b==0:
        return max(0.,poisson_lower(n,s)*(1.-1.e-9)-1.e-200)
    s = min(s,n*CAP)
    return min(1.,(1<<b)*min(LAW.sf(n,s),BOUND.bounds(n,s)[0]))


def certified(target, n, truth, rivals):
    """Stage y needs threshold, y+1 also uniqueness, y+2 also width choice."""
    p = upper(n,truth,target)
    if target and rivals[target]>=truth:
        return p,1
    if any(lower(n,s,b)<=p for b,s in rivals.items() if b!=target):
        return p,2
    return p,3


def inspect(env,bits):
    p = np.empty(env.low.shape)
    stage = np.zeros_like(p,dtype=np.int8)
    for i in np.ndindex(p.shape):
        p[i],stage[i] = certified(bits,int(env.units[i]),int(env.low[i]),
                                  {b:int(x[i]) for b,x in env.high.items()})
    return p,stage


def verdict(p,stage,alpha):
    return np.where(3*p<=alpha,stage,0)


def _events(race,ids,starts,ends):
    events,rows = {},[]
    for left,right in [(0,0),*zip(starts,ends,strict=True)]:
        variant = ids[:left]+ids[right:]
        addresses = race.addresses(variant)
        row = np.array([events.setdefault((a,t),len(events))
                        for i,(a,t) in enumerate(zip(addresses,variant,strict=True))
                        if left==right or i!=left],dtype=np.intp)
        rows.append(row)
    if len(events)>3000:
        raise ValueError("base contribution cache too large")
    return events, rows


def _all(reader,hist,rows):
    dense = event_weights(*reader.tables(hist),reader.bits)
    first = len(rows[0])
    original = dense[:first].sum(axis=0,dtype=np.int32)
    for row in rows[1:]:
        remove,add = changed(row,first)
        v = original.copy()
        for j in remove:
            v -= dense[j]
        for j in add:
            v += dense[j]
        yield v


def _bases(reader,hist,rows,exclude):
    """By upper byte plus a control pooling the full message space."""
    maxima = np.empty((len(rows)-1,257),dtype=np.int32)
    truth = np.zeros(len(rows)-1,dtype=np.int32)
    for j,v in enumerate(_all(reader,hist,rows)):
        if exclude is not None:
            truth[j] = v[exclude]
            v[exclude] = SENTINEL
        maxima[j,:256] = v.reshape(256,-1).max(axis=1)
        maxima[j,256] = maxima[j,:256].max()
    return maxima,truth


def _changes(reader, token, successor, first, dropped, k):
    """Return max changes (position, multiplicity, group) for one predecessor."""
    m = len(successor)
    width = int(dropped.max())
    out = np.zeros((len(first),k,257),dtype=np.int32)
    if m*(width+k+1)>1024:
        # Coarse fallback keeps memory bounded on highly repetitive inputs.
        out[:] = ((m-first)*CAP)[:,None,None]
        return out
    hist = {}
    indices = np.zeros((m,k+width+1),dtype=np.intp)
    for h,t in enumerate(successor):
        for d in range(max(-h,-width),k+1):
            code = cell((token,h+d),t)
            indices[h,d+width] = hist.setdefault(code,len(hist))
    dense = event_weights(*reader.tables(dict.fromkeys(hist,1)),reader.bits)
    for i,d in sorted(set(zip(first,dropped,strict=True))):
        acc = np.zeros((k+1,1<<reader.bits),dtype=np.int32)
        for h in range(i,m):
            acc += dense[indices[h,width-d:width-d+k+1]]
        acc[1:] -= acc[0]
        groups = acc[1:].reshape(k,256,-1).max(axis=2)
        mask = (first==i)&(dropped==d)
        out[mask,:,:256] = groups
        out[mask,:,256] = groups.max(axis=1)
    return out


def _upper_shifts(reader,ids,starts,ends,k):
    """DP on multiplicity with an optional leading-space ID and one alphabet."""
    n = len(starts)
    interior = np.zeros((2,n,k+1,257),dtype=np.int32)
    lead = np.zeros((2,n,257),dtype=np.int32)
    locations = defaultdict(list)
    for i,t in enumerate(ids[:-1]):
        locations[t].append(i)
    for c,positions in locations.items():
        w = int(np.searchsorted(ends,positions[-1],side="right"))
        if w==0:
            continue
        first = np.searchsorted(positions,ends[:w])
        dropped = first-np.searchsorted(positions,starts[:w])
        diff = _changes(reader,c,[ids[i+1] for i in positions],first,dropped,k)
        piece = reader.classes.tok.id_to_token(c)
        leading = piece.startswith("Ġ")
        content = piece[1:] if leading else piece
        for lang in (0,1) if not content else (int(not content.isascii()),):
            if leading:
                old = lead[lang,:w]
                np.maximum(old,diff[:,0],out=old)
            else:
                work = interior[lang,:w]
                initial = work.copy()
                for e in range(1,k+1):
                    np.maximum(work[:,e:],initial[:,:-e]+diff[:,e-1:e],out=work[:,e:])
    interior[:,1:,1:] = lead[:,1:,None,:]+interior[:,1:,:-1]
    return np.maximum(*interior[:,:,1:])


class ReplacementCheck:
    """Research profile for the pinned, unmodified Qwen S5-L0 reader."""
    def __init__(self, reader):
        if type(reader) is not ProsePayload or reader.score_law is not None:
            raise TypeError("use the original S5-L0 reader")
        # Verify the exact Qwen BPE and lexical boundary contract.
        LocalCertificate(reader.local)
        self.reader = reader

    def envelope(self, text, bits, value, *, k=6):
        _require(bits,value,.01)
        local = self.reader.local
        ids,start,end = partition(local,text,k)
        known_n = len(ids) - (end-start)
        n = known_n[:,None] + np.arange(1,k+1)
        lost = (end<len(ids))[:,None] + np.arange(1,k+1)
        cost = _Cost(local,complement=bits!=0)
        z,base,_,_ = cost._ranges(ids,start,end,k)
        if bits:
            hi = {0:n*GAMMA-z[2]}
            unique = {0:n[:,:1]*GAMMA-base[:,None]}
            width = self.reader.encoders[bits]
            encoder = WalshLocal(width.classes,local.key,bits=bits,message=value)
            z,base,_,_ = _Cost(local,encoder)._ranges(ids,start,end,k)
        else:
            hi,unique = {},{}
        low,fresh_low = z[2],base[:,None]
        events,rows = _events(local,ids,start,end)
        hist = {cell(a,t):1 for a,t in events}
        broad = dict(hi)
        for b,field in self.reader.encoders.items():
            maxima,truth = _bases(field,hist,rows,value if b==bits else None)
            if b==bits and not np.array_equal(truth,base):
                raise ArithmeticError("target score mismatch")
            delta = _upper_shifts(field,ids,start,end,k)
            full = maxima[:,None,:]+delta
            broad[b] = full[:,:,256]+lost*CAP
            hi[b] = full[:,:,:256].max(axis=2)+lost*CAP
            unique[b] = maxima[:,256,None]+lost[:,:1]*CAP
            if (hi[b]>broad[b]).any() or (unique[b]>hi[b][:,:1]).any():
                raise ArithmeticError("inconsistent relaxation")
        return Packet(Envelope(n,low,broad),Envelope(n,low,hi),
                      Envelope(n[:,:1],fresh_low,unique),ids,start,end)

    def finite(self, packet, word, bits, value):
        """Refine the one-token bound for types that also occur in the suffix.

        Re-encode candidate canonical words to exclude non-word and partial
        pieces. Do not retain candidate words, or disclose which one controls
        the test. The sender only gets aggregate certificate decisions.
        """
        local = self.reader.local
        left,right = int(packet.starts[word]),int(packet.ends[word])
        ids = packet.ids
        events = {event:i for i,event in enumerate(zip(local.addresses(ids),ids,strict=True))}
        rows = [np.arange(len(ids),dtype=np.intp)]
        n = len(ids) - right + left+1
        for c in sorted(set(ids[right:-1])):
            term = local.tok.decode([c],skip_special_tokens=False)
            w = words(term)
            if (len(w)!=1 or (" " if left else "")+w[0]!=term or
                    local.tok.encode(term,add_special_tokens=False).ids!=[c]):
                continue
            variant = ids[:left]+[c]+ids[right:]
            row = [events.setdefault((a,t),len(events))
                   for a,t in zip(local.addresses(variant),variant,strict=True)]
            rows.append(np.asarray(row,dtype=np.intp))
        m = len(rows)-1
        if not m:
            return [(0.,3)]
        if len(events)>3000:
            return [(1.,0)]
        hist = {cell(a,t):1 for a,t in events}
        cost = _Cost(local)
        gamma_values = np.array([cost._value(*a,t) for a,t in events],dtype=np.int64)
        gamma = np.array([int(gamma_values[v].sum()) for v in rows[1:]],dtype=np.int64)
        truth, rival = gamma, ({} if bits==0 else {0:gamma+n})
        for b,field in self.reader.encoders.items():
            maxima,target = _bases(field,hist,rows,value if b==bits else None)
            if b==bits:
                truth = target
            rival[b] = maxima[:,-1]
        return [certified(bits,n,int(truth[j]),{b:int(v[j]) for b,v in rival.items()})
                for j in range(m)]

    def certify(self, text, bits, value, *, k=6):
        """Nested stages for each K and level. 3 alone is a complete certificate."""
        return self.evaluate(text,bits,value,k=k)[0]

    def evaluate(self, text, bits, value, *, k=6):
        _require(bits,value,.01)
        if type(k) is not int or not 1<=k<=6:
            raise ValueError("budget outside protocol")
        if len(words(text))<MIN_WORDS:
            return {},None
        if len(self.reader.local.ids(text))+k>512:
            raise ValueError("text outside protocol")
        hit = self.reader.detect(text,alpha=.01)
        if not hit.detected or (hit.bits,hit.value)!=(bits,value):
            return {},None
        packet = self.envelope(text,bits,value,k=k)
        p0,s0 = inspect(packet.broad,bits)
        p1,s1 = inspect(packet.groups,bits)
        pf,sf = inspect(packet.fresh,bits)
        if not (np.array_equal(p0,p1) and np.all(s0<=s1)):
            raise ArithmeticError("group refinement weakened the bound")
        exact = {}
        out = {}
        for level in LEVELS:
            if hit.p>level:
                continue
            coarse = verdict(p0,s0,level)
            grouped = verdict(p1,s1,level)
            fresh = verdict(pf,sf,level)
            final = grouped.copy()
            if np.all(fresh==3):
                for i in np.flatnonzero(grouped[:,0]<3):
                    if i not in exact:
                        exact[i] = self.finite(packet,int(i),bits,value)
                    if not all(stage==3 and 3*p<=level for p,stage in exact[i]):
                        break
                    final[i,0] = 3
            def collapse(arr):
                return np.minimum.accumulate(arr.min(axis=0)).tolist()
            out[str(level)] = dict(broad=collapse(coarse),groups=collapse(grouped),
                                   full=collapse(final),fresh=collapse(fresh))
        return out,packet
