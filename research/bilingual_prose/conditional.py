"""S20d. Integrate the independent Gaussian component not seen by the writer."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.special import ndtr

from .optimize import dual, one

CUT = 1.e-11
GL_X, GL_W = np.polynomial.legendre.leggauss(48)


@dataclass
class Active:
    basis: np.ndarray
    shape: tuple[int, int]
    defect: float
    smallest: float
    omitted: float

    def project(self, rows):
        return (rows @ self.basis.T) @ self.basis


def subspace(problems):
    """Each A,B is a list of K_j by d arrays on the shared, addressed reader field."""
    rows = []
    for a,b in problems:
        if len(a) != len(b) or not a:
            raise ValueError("Missing or incompatible slots")
        for u,v in zip(a,b,strict=True):
            if u.shape != v.shape or u.ndim != 2 or not len(u):
                raise ValueError("Incompatible alternatives")
            rows.extend([u[1:]-u[:1],v[1:]-v[:1]])
        rows.append(sum(u[:1]-v[:1] for u,v in zip(a,b,strict=True)))
    contrast = np.concatenate(rows)
    if not np.all(np.isfinite(contrast)):
        raise ValueError("Nonfinite feature")
    _, singular, right = np.linalg.svd(contrast,full_matrices=False)
    rank = int(np.count_nonzero(singular > CUT))
    basis = right[:rank]
    defect = float(np.max(np.abs(contrast-(contrast@basis.T)@basis)))
    if defect > CUT:
        raise ArithmeticError("Unstable comparison span")
    return Active(basis,contrast.shape,defect,
                  float(singular[rank-1]) if rank else 0.,
                  float(singular[rank]) if rank < len(singular) else 0.)


def decision(problem, keys):
    """All decisions share the same 2-D score arrays."""
    a,b = [[v @ keys.T for v in group] for group in problem]
    return {"dual":dual(a,b).choices, "A":one(a),
            "half":one([x+y for x,y in zip(a,b,strict=True)]),
            "plain":np.zeros((len(a),len(keys)),dtype=int)}


def picked(group, indices):
    """Unit vectors when groups live in disjoint slots and each row has norm one."""
    return sum(table[idx] for table,idx in zip(group,indices,strict=True))/sqrt(len(group))


def standard_pair(x,y,rho):
    """P(X>=x and Y>=y); angular Plackett identity with exact limiting branches."""
    x,y,rho = np.broadcast_arrays(np.asarray(x,float), np.asarray(y,float), np.asarray(rho,float))
    if (np.abs(rho) > 1+1e-10).any():
        raise ValueError("Invalid correlation")
    a,b = ndtr(-x),ndtr(-y)
    lo,hi = np.maximum(0.,a+b-1.),np.minimum(a,b)
    out = np.where(rho > 0.,hi,lo)
    use = (np.abs(rho) < 1.-1.e-12) & (hi > lo)
    if use.any():
        h = np.arcsin(rho[use])/2
        plus,minus = (x[use]+y[use])**2/4, (x[use]-y[use])**2/4
        integral = np.zeros_like(h)
        for node,weight in zip(GL_X,GL_W,strict=True):
            t = np.sin(h*(node+1.))
            integral += weight*np.exp(-plus/(1.+t)-minus/(1.-t))
        v = (a*b)[use]+h*integral/(2*np.pi)
        out[use] = np.clip(v,lo[use],hi[use])
    return out


def marginal(c,mean,var):
    mean,var = np.broadcast_arrays(np.asarray(mean,float),np.asarray(var,float))
    if (var < -CUT).any():
        raise ValueError("Negative variance")
    return np.where(var > CUT,ndtr((mean-c)/np.sqrt(np.maximum(var,CUT))),(mean >= c).astype(float))


def paired_tail(c, a, va, b, vb, cov):
    a,va,b,vb,cov = np.broadcast_arrays(*[np.asarray(t,float) for t in (a,va,b,vb,cov)])
    out = np.asarray(marginal(c,a,va)*marginal(c,b,vb))
    use = (va > CUT) & (vb > CUT)
    if use.any():
        x,y = (c-a[use])/np.sqrt(va[use]), (c-b[use])/np.sqrt(vb[use])
        corr = cov[use]/np.sqrt(va[use]*vb[use])
        out[use] = standard_pair(x,y,corr)
    return out
