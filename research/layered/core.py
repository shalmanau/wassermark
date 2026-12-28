"""Hierarchical S14 scores for a fixed discrete channel and conditional error control."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import struct

import numpy as np
from research.local_reliability.score import Q,B,addresses,all_scores,tail,law
from .information import partitions


def identifier(bits,number):
    if bits==0 and number is None:
        return 0
    if bits not in (8,16) or type(number) is not int or not 0<=number<(1<<bits):
        raise ValueError('invalid message')
    return 2*(number+1) if bits==8 else (number<<1)|1


PARITY17=np.fromiter((i.bit_count()&1 for i in range(1<<17)),dtype=np.uint8)
ROWS=struct.Struct('<5I')


def labels(cells,seed,key):
    """Simulation of fresh matrices, with a different namespace for each pilot key."""
    context=struct.pack('<II',seed,key)
    src=b''.join(hashlib.blake2b(c,digest_size=ROWS.size,key=context,person=b'S14.matrix.v1').digest()
                 for c in cells)
    return np.frombuffer(src,dtype='<u4').reshape(-1,B)&((1<<17)-1)


def translate(symbols,matrix,message):
    if not 0<=message<1<<17:
        raise ValueError('invalid vector')
    z=symbols.copy()
    for i in range(B):
        z^=PARITY17[matrix[:,i]&message].astype(z.dtype)<<i
    return z


def grouped_scores(z,matrix,groups,tables):
    """Short indices i mean 2i, long indices i mean 2i+1, in the same 17-bit code."""
    short=addresses(((matrix>>1)&511).astype(np.uint16))
    long=addresses((matrix>>1).astype(np.uint16))
    a=all_scores(9,short,z,groups,tables)
    b=all_scores(16,long,translate(z,matrix,1),groups,tables)
    return {0:a[:1],8:a[1:257],16:b}


def conditional_counts(symbols,kind,k):
    if k not in (0,1,2):
        raise ValueError('unknown experiment')
    j=(kind.astype(np.int64)<<k)+(symbols.astype(np.int64)>>(B-k))
    return tuple(map(int,np.bincount(j,minlength=2<<k)))


@lru_cache(maxsize=256)
def conditional_law(tables,counts,k):
    """Condition exactly on the coarse classes, then convolve over the residuals."""
    if len(counts)!=2<<k:
        raise ValueError('wrong conditioning dimensions')
    n=Q>>k
    blocks=[]
    for i,t in enumerate(tables):
        for j in range(1<<k):
            size=counts[(i<<k)+j]
            block=t[j*n:(j+1)*n]
            # Use a length-32 array to share the same nonnegative PMF cache.
            if size:
                blocks.append(law(block*(1<<k)).pmf(size))
    if not blocks:
        return np.ones(1)
    blocks.sort(key=len)
    p=blocks[0]
    for b in blocks[1:]:
        p=np.convolve(p,b)
    return np.minimum(1.,p[::-1].cumsum()[::-1]*(1.+1.e-9)+1.e-200)


@lru_cache(maxsize=3)
def head_table(k):
    return tuple(tuple(r['coarse']) for r in partitions(k)['by_group'])


@dataclass(frozen=True)
class Decision:
    presence_p:float
    coarse_p:float
    full_p:float
    payload_p:float
    width:int
    value:int|None
    unique:bool

    def status(self,bits,value,alpha):
        if self.presence_p>alpha:
            return 'absent'
        if self.payload_p>alpha or not self.unique:
            return 'partial'
        return 'right' if (self.width,self.value)==(bits,value) else 'wrong'


def evaluate(z,matrix,kind,k,tables):
    if len(z)==0 or not len(z)==len(matrix)==len(kind):
        raise ValueError('bad event count')
    if not 0<=k<=2 or (k and np.any(matrix[:,B-k:])):
        raise ValueError('non-shared pilot')
    sizes=tuple(map(int,np.bincount(kind,minlength=2)))
    full=grouped_scores(z,matrix,kind,tables)
    choices=[]
    for b,v in full.items():
        best=int(v.argmax())
        score=int(v[best])
        cost=3*len(v)
        val=cost*tail(tables,sizes,score)
        choices.append((val,b,best if b else None,int(np.count_nonzero(v==score)),score,cost))
    choices.sort()
    joint,width,value,ties,score,cost=choices[0]
    unique=ties==1 and joint<choices[1][0]
    if not k:
        p=min(1.,joint)
        return Decision(p,1.,p,p,width,value,unique)
    head=head_table(k)
    pilot=int(np.asarray(head)[kind,z].sum())
    coarse=tail(head,sizes,pilot)
    sizes_joint=conditional_counts(z,kind,k)
    dist=conditional_law(tables,sizes_joint,k)
    if score>=len(dist):
        raise ArithmeticError('impossible conditional score')
    residual=cost*float(dist[score])
    return Decision(min(1.,2.*min(coarse,joint)),coarse,min(1.,joint),min(1.,residual),
                    width,value,unique)
