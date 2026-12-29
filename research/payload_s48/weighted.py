"""Public weighted read-out. Inputs are normalized word classes and frozen features."""
from __future__ import annotations

import numpy as np

from .code import DAMAGE, Read, W, WIDTHS, OFFSET, index, project, all_scores
from .weight_law import MIX, counts, envelope, schedules


def sums(base, rows, coeff):
    # Repetition here computes integer scores, not an independence assumption.
    return all_scores(np.repeat(base,coeff),np.repeat(rows,coeff,axis=0))


def stable(base, rows, coeff, neighbor, totals, bits, value, alpha):
    """Exact over the enlarged channel with arbitrary replacement coefficients."""
    m = index(bits,value)
    truth = base^project(rows,m)
    w = W[truth]
    j = WIDTHS.index(bits)
    true_sum = int(totals[bits][value or 0])
    need, cost = envelope(coeff,w[None,:],alpha,neighbor=neighbor)
    if true_sum<need[0,j]:
        return False
    for r, b in enumerate(WIDTHS):
        possible = np.flatnonzero(totals[b]>=true_sum-cost[0,j,r])
        possible = possible[possible+OFFSET[b]!=m]
        for k in range(0,len(possible),256):
            choices = possible[k:k+256]
            delta = project(rows,m^(OFFSET[b]+choices))
            difference = w[:,None]-W[truth[:,None]^delta]
            gap = true_sum-totals[b][choices]
            for a,l,idx,cases in schedules(coeff,neighbor):
                old = a*difference[idx]
                next_gap = difference[idx+1] if l>=0 else 0
                x = DAMAGE[delta[idx]]
                for u,v,shape in cases:
                    cut = MIX.cuts(*shape,alpha)
                    limit = gap+cut[r]-cut[j]
                    if np.any(old+u*x+(l-v)*next_gap>=limit[None,:]):
                        return False
    return True


def weighted(base,rows,coeff,alpha=.01,*,neighbor=False,certify=True):
    n = len(base)
    if n<8:
        return Read(0,None,False,1.,"short")
    base,rows,coeff = map(np.asarray,(base,rows,coeff))
    if (coeff.shape!=(n,) or rows.shape!=(n,5) or not np.isin(coeff,(0,1,2)).all()
            or np.any((base<0)|(base>=32))):
        raise ValueError("invalid input layout")
    coeff = coeff.astype(int)
    terms = sums(base,rows,coeff)
    c = counts(coeff)
    k = MIX.cuts(*c,alpha)
    margins = {b:terms[b]-cut for b,cut in zip(WIDTHS,k,strict=True)}
    bits = max(WIDTHS,key=lambda b:margins[b].max())
    high = int(margins[bits].max())
    tails = [float((3<<b)*MIX.tail(*c,int(terms[b].max()))) for b in WIDTHS]
    p = min(1.,*tails)
    if high<0:
        return Read(0,None,False,p,"outside")
    if sum(np.count_nonzero(m==high) for m in margins.values())!=1:
        return Read(0,None,False,p,"tie")
    value = int(margins[bits].argmax()) if bits else None
    guarantee = certify and stable(base,rows,coeff,neighbor,terms,bits,value,alpha)
    # Failure need not have a real word witness because not every adjacent
    # pair of weight assignments has to be realized by a lexical edit.
    return Read(bits,value,True,p,"payload" if bits else "presence",guarantee)


def detect(field,tok,text,book,fit,alpha=.01):
    base,rows = field.layout(tok,text)
    coeff = fit.weights(book.features(text))
    return weighted(base,rows,coeff,alpha,neighbor=fit.neighbor)
