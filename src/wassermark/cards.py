"""Small public API for freely permutable lists of independent short texts.

The marker changes only order. Its p-value is calibrated over independently
sampled keys, not arbitrary reused-key text distributions.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import secrets

import numpy as np

from .assignment import Detection, assign_items, calibrated_pvalue, slot_key, slot_scores
from .smooth import smooth_log, smooth_reference, smooth_root
from . import fractional

RELATIVE={'u6':'U','r6':'R'}
PROFILES=('ma1','iid',*RELATIVE)


@dataclass(frozen=True)
class RelativeResult:
    valid: bool
    n_items: int
    z: float | None
    pvalue: float
    mode: str


def _check_slots(n):
    if not 2<=n<=32:
        raise ValueError('This tool accepts 2 to 32 slots.')


def _check_profile(profile):
    if profile not in PROFILES:
        raise ValueError('Choose ma1, iid, u6 or r6.')


def _directions(slots,profile):
    _check_profile(profile)
    if profile in RELATIVE:
        if slots is not None:
            raise ValueError('Relative profiles do not take a slot count.')
        return 6
    n=12 if slots is None else slots
    _check_slots(n)
    return n


def write_key(path,slots=None,profile='ma1'):
    """Draw independent Gaussian directions and write a new owner-only file."""
    base=slot_key(secrets.randbits(256),_directions(slots,profile),384)
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as stream:
        np.savez(stream,base=base,profile=profile,version=1)


@lru_cache(maxsize=24)
def _reference(m,n,profile):
    table=smooth_reference(m,n,profile,draws=19999,seed=37001)
    table.flags.writeable=False
    return table


class CardMarker:
    """One encoder-agnostic interface for H5a, H5b and H8. Use normalized vectors."""

    def __init__(self,base,profile='ma1'):
        base=np.asarray(base,dtype=np.float64)
        if base.ndim!=2 or not np.isfinite(base).all() or base.shape[1]<base.shape[0]-1:
            raise ValueError('expected a finite matrix of Gaussian directions')
        _check_slots(len(base))
        _check_profile(profile)
        self.profile=profile
        self.relative=profile in RELATIVE
        if self.relative:
            if len(base)!=6:
                raise ValueError('relative profiles require six anchors')
            self.key=base.copy()
        else:
            self.key=smooth_root(len(base),profile)@base
        self.key.flags.writeable=False

    @classmethod
    def load(cls,path):
        with np.load(Path(path),allow_pickle=False) as data:
            if set(data.files)!={'base','profile','version'} or int(data['version'])!=1:
                raise ValueError('unsupported key format')
            return cls(data['base'],str(data['profile']))

    @classmethod
    def demo(cls,slots=None,profile='ma1',dim=384):
        """Public directions used by the illustrative website. Do not deploy."""
        return cls(slot_key(2027,_directions(slots,profile),dim),profile)

    def order(self,embeddings):
        """Return a permutation of all rows or None if safe marking is impossible."""
        _check_slots(len(embeddings))
        if self.relative:
            return fractional.mark(embeddings,self.key,geometry=RELATIVE[self.profile])
        if len(embeddings)!=len(self.key):
            raise ValueError('marking requires exactly the number of items in the key')
        return assign_items(embeddings,self.key)

    def detect(self,embeddings):
        """One predeclared test. Original text, generator and prompt are not inputs."""
        m,n=len(embeddings),len(self.key)
        _check_slots(m)
        if self.relative:
            result=fractional.detect(embeddings,self.key,geometry=RELATIVE[self.profile])
            return RelativeResult(not result.abstained,m,result.z,result.pvalue,
                                  f'{self.profile}:random-key-normal')
        s=slot_scores(embeddings,self.key)
        mode=f'{self.profile}:random-key-mc-19999'
        if s is None:
            return Detection(False,m,n,None,1.,mode)
        log_e=float(smooth_log(s,self.profile))
        ref=_reference(m,n,self.profile)
        return Detection(True,m,n,log_e,float(calibrated_pvalue(log_e,ref)),mode)


def texts(items):
    if not isinstance(items,list):
        raise ValueError('expected a JSON array')
    _check_slots(len(items))
    result=[]
    for item in items:
        s=item.get('text') if isinstance(item,dict) else item
        if not isinstance(s,str) or not s.strip():
            raise ValueError('each item must be a nonempty string or have a text field')
        result.append(s)
    return result


def encode(items,encoder):
    rows=texts(items)
    vectors=[]
    for i,text in enumerate(rows):
        if encoder.tokenizer.encode(text).overflowing:
            raise ValueError(f'item {i+1} exceeds the 128-token encoder limit')
        vectors.append(encoder.encode(text))
    return np.stack(vectors)
