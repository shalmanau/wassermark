"""Half of the positions protect a common signal. The other half use all bits."""
from functools import lru_cache
import hashlib
import struct
import numpy as np
from research.local_reliability.score import law,tail
from .core import Decision,grouped_scores,head_table


def schedule(cells,seed,key):
    ctx=struct.pack('<II',seed,key)
    return np.fromiter((hashlib.blake2b(c,digest_size=1,key=ctx,person=b'S14.assign.v1').digest()[0]
                        for c in cells),dtype=np.uint8,count=len(cells))


@lru_cache(maxsize=128)
def conditional(tables,counts):
    if len(counts)!=6:
        raise ValueError('expected six categories')
    pieces=[]
    for i,t in enumerate(tables):
        for j,sub in enumerate((t,t[:16]*2,t[16:]*2)):
            n=counts[3*i+j]
            if n:
                a=np.asarray(sub)
                pieces.append((n*int(a.min()),law(tuple(map(int,a-a.min()))).pmf(n)))
    shift=sum(z[0] for z in pieces)
    arrays=sorted([p for _,p in pieces],key=len)
    p=arrays[0]
    for q in arrays[1:]:
        p=np.convolve(p,q)
    return shift,np.minimum(1.,np.cumsum(p[::-1])[::-1]*(1+1e-9)+1e-200)


def counts(z,kinds,mask):
    return tuple(map(int,np.bincount(kinds.astype(int)*3+(1+(z>>4))*mask,minlength=6)))


def evaluate(z,matrix,kinds,mask,tables):
    if not len(z) or np.any(matrix[mask,4]):
        raise ValueError('coarse mark is not shared')
    n=tuple(map(int,np.bincount(kinds,minlength=2)))
    choices=[]
    for b,a in grouped_scores(z,matrix,kinds,tables).items():
        best=int(a.argmax())
        score=int(a[best])
        cost=3*len(a)
        val=cost*tail(tables,n,score)
        choices.append((val,b,best if b else None,int(np.count_nonzero(a==score)),score,cost))
    choices.sort()
    joint,width,value,ties,score,cost=choices[0]
    unique=ties==1 and joint<choices[1][0]
    if not np.any(mask):
        p=min(1.,joint)
        return Decision(p,1.,p,p,width,value,unique)
    head=head_table(1)
    hsum=int(np.asarray(head)[kinds[mask],z[mask]].sum())
    coarse=tail(head,tuple(map(int,np.bincount(kinds[mask],minlength=2))),hsum)
    shift,sf=conditional(tables,counts(z,kinds,mask))
    if not shift<=score<shift+len(sf):
        raise ArithmeticError('impossible score')
    residual=cost*float(sf[score-shift])
    return Decision(min(1.,2.*min(coarse,joint)),coarse,min(1.,joint),min(1.,residual),
                    width,value,unique)


def status(pred,b,v,alpha):
    if pred.presence_p>alpha:
        return 'absent'
    if pred.payload_p>min(alpha,.001) or not pred.unique:
        return 'partial'
    return 'right' if (pred.width,pred.value)==(b,v) else 'wrong'
