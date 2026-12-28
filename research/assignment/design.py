"""Frozen partitions and paired, key-independent distortions for H5c."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


def lang_id(lang):
    if len(lang)!=3 or not lang.isascii() or not lang.islower() or not lang.isalpha():
        raise ValueError('expected three-letter language')
    return int.from_bytes(lang.encode('ascii'),'big')


def rng(*seed):
    return np.random.Generator(np.random.PCG64(seed))


def row_order(lang,count):
    """Shuffle *after* deduplication so large components cannot skew calibration."""
    if count<96 or count%96:
        raise ValueError('expected a positive multiple of 96 pairs')
    return rng(116903,lang_id(lang)).permutation(count)


@dataclass(frozen=True)
class Attack:
    """Remove by source identity, then reorder by positions of surviving items."""
    keep: np.ndarray
    positions: np.ndarray

    def apply(self, orders):
        orders=np.asarray(orders)
        b,m=self.positions.shape
        if orders.shape!=self.keep.shape:
            raise ValueError('orders and masks must have the same shape')
        live=np.take_along_axis(self.keep,orders,axis=-1)
        return np.take_along_axis(orders[live].reshape(b,m),self.positions,axis=-1)


def attacks(lang,n,count):
    """Return one deterministic plan for the calibration and test rows together."""
    if n not in (8,12,16) or count<1 or count%2:
        raise ValueError('need n=8/12/16 and evenly many rows')
    base=np.broadcast_to(np.arange(n),(count,n))
    live=np.ones_like(base,dtype=bool)
    cols=np.broadcast_to(np.arange(n-n//4),(count,n-n//4))
    r=rng(116904,lang_id(lang),n)
    keep=r.permuted(base,axis=1)>=n//4
    shuffle=r.permuted(base,axis=1)
    # Choose q non-touching edges from n-1. Removing one extra position
    # after each previously chosen edge is a bijection with plain subsets.
    q=n//4
    starts=r.permuted(base[:,:n-q],axis=1)[:,:q]
    starts=np.sort(starts,axis=1)+np.arange(q)
    swap=base.copy()
    rows=np.arange(count)[:,None]
    swap[rows,starts]=starts+1
    swap[rows,starts+1]=starts
    return {'none':Attack(live,base),'delete':Attack(keep,cols),
            'swap':Attack(live,swap),'shuffle':Attack(live,shuffle)}


def digest(x):
    return hashlib.sha256(np.asarray(x,dtype='<i8').tobytes()).hexdigest()


def manifest(lang,count):
    ids=row_order(lang,count)
    record=dict(first=digest(ids[:count//2]),second=digest(ids[count//2:]),distortions={})
    for n in (8,12,16):
        orders=np.broadcast_to(np.arange(n),(count//n,n))
        record['distortions'][str(n)]={k:digest(plan.apply(orders)) for k,plan in attacks(lang,n,count//n).items()}
    return record


if __name__=='__main__':
    here=Path(__file__).parent
    records={}
    for path in sorted((here/'ids').glob('*.json')):
        entry=json.loads(path.read_text())
        records[entry['lang']]=manifest(entry['lang'],entry['pairs'])
    print(json.dumps(records,indent=2))
