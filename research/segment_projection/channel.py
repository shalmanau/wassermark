"""Finite alphabets: LP and independent rational certificates for GRAPH.md."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from math import comb
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import coo_matrix


def sparse(rows,nvars):
    ijv=[(r,k,float(v)) for r,row in enumerate(rows) for k,v in row.items()]
    r,c,values=zip(*ijv)
    return coo_matrix((values,(r,c)),shape=(len(rows),nvars)).tocsr()


def cost(A,b,rows,rhs,n,eq=None,target=None):
    """Thread count is a HiGHS setting forwarded by scipy."""
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,
                                message='Unrecognized options detected.*')
        args={} if eq is None else dict(A_eq=sparse([eq],n),b_eq=[float(target)])
        res=linprog(-np.asarray(A,float),A_ub=sparse(rows,n),
                    b_ub=np.asarray(rhs,float),bounds=b,method='highs-ds',
                    options={'threads':1,'primal_feasibility_tolerance':1.e-9,
                             'dual_feasibility_tolerance':1.e-9},**args)
    if not res.success:
        raise ArithmeticError(res.message)
    return res


def rational(v):
    """Prefer a small exact fraction if possible; always verify independently."""
    f=F(float(v)).limit_denominator(10**7)
    return f if abs(float(f)-v)<1.e-12 else F(round(float(v)*10**12),10**12)


@dataclass
class Channel:
    # Each row maps output symbols to probabilities. The first K outputs are
    # the K originals. Additional outputs carry no clean obligations.
    # None denotes an observation with mandatory rejection.
    rows:list
    M:int
    alpha:F
    law:list | None=None

    def __post_init__(self):
        if not self.rows or not isinstance(self.M,int) or self.M<=0:
            raise ValueError('Non-empty rows and a positive message count required')
        self.rows=[{j:F(p) for j,p in row.items() if p} for row in self.rows]
        if any(sum(row.values())!=1 or any(p<0 or (j is not None and j<0) for j,p in row.items()) for row in self.rows):
            raise ValueError('Rows must be probability measures')
        self.failure=[row.pop(None,F()) for row in self.rows]
        self.alpha=F(self.alpha)
        if not 0<=self.alpha<=1:
            raise ValueError('Invalid error level')
        self.k=len(self.rows)
        self.n=max(self.k,1+max(max(r,default=-1) for r in self.rows))
        self.diagonal=[row.get(i,F(0)) for i,row in enumerate(self.rows)]
        self.incoming=[[] for _ in range(self.n)]
        for i,row in enumerate(self.rows):
            for j,w in row.items():
                if i!=j:
                    self.incoming[j].append((w,i))
        for col in self.incoming:
            col.sort(reverse=True)
        self.cap=[self.alpha]*self.k
        if self.law is not None:
            law=list(map(F,self.law))
            if len(law)!=self.k or min(law)<0 or sum(law)!=1:
                raise ValueError('Invalid fixed output law')
            self.cap=[min(self.alpha,self.M*v) for v in law]
        self.pmax=min(F(1),sum(self.cap)/self.M)
        self.r=max(len(set(row)|{i}) for i,row in enumerate(self.rows))

    def primal_value(self,x):
        """Fill each non-diagonal budget in descending order of benefit."""
        if len(x)!=self.k or any(not 0<=a<=b for a,b in zip(x,self.cap)):
            raise ValueError('Bad centre masses')
        if sum(x)>self.M:
            raise ValueError('Too many active messages')
        value=sum(p*a for p,a in zip(self.diagonal,x))
        for j,incoming in enumerate(self.incoming):
            room=self.alpha-(x[j] if j<self.k else 0)
            for w,i in incoming:
                if not room:
                    break
                assigned=min(x[i],room)
                value+=assigned*w
                room-=assigned
        return value/self.M

    def dual_value(self,u,t,exact_clean):
        """Weak duality by column prices u and a total-centre price t."""
        if len(u)!=self.n or min(u)<0 or (not exact_clean and t<0):
            raise ValueError('Bad dual prices')
        total=t*self.M*(self.pmax if exact_clean else 1)+self.alpha*sum(u)
        for i,row in enumerate(self.rows):
            gain=self.diagonal[i]-u[i]-t+sum(max(0,w-u[j]) for j,w in row.items() if j!=i)
            total+=self.cap[i]*max(0,gain)
        return total/self.M

    def verify(self,cert,exact_clean=False):
        x=[F(v) for v in cert['x']]
        u=[F(v) for v in cert['u']]
        t=F(cert['t'])
        lower=self.primal_value(x)
        upper=self.dual_value(u,t,exact_clean)
        p=sum(x)/self.M
        if (exact_clean and p!=self.pmax) or not 0<=lower<=p<=self.pmax or lower>upper:
            raise ArithmeticError((p,lower,upper))
        return dict(lower=str(lower),upper=str(upper),lower_float=float(lower),
                    upper_float=float(upper),p=str(p),gap=float(upper-lower),
                    LP_attainable=self.M==1 or self.r*self.alpha<=1 or self.M*self.pmax<=1)

    def optimize(self,exact_clean=False):
        # Sparse primal (1). Bounds on centres are also implicit in the matrix
        # of incoming loads, but explicit bounds make dual recovery simpler.
        edges=[(i,j,w) for i,row in enumerate(self.rows) for j,w in row.items() if i!=j]
        size=self.k+len(edges)
        incoming=[{j:1} if j<self.k else {} for j in range(self.n)]
        pair=[]
        for l,(i,j,_) in enumerate(edges,self.k):
            incoming[j][l]=1
            pair.append({l:1,i:-1})
        rows=incoming+pair
        rhs=[self.alpha]*self.n+[0]*len(pair)
        mass={i:1 for i in range(self.k)}
        if not exact_clean:
            rows.append(mass)
            # K+1 is a strictly slack bound whenever M>K, even for
            # 64-bit messages. Do not lose an integer at floating conversion.
            rhs.append(min(self.M,self.k+1))
        res=cost(self.diagonal+[w for _,_,w in edges],
                 [(0,float(c)) for c in self.cap]+[(0,None)]*len(edges),
                 rows,rhs,size,mass if exact_clean else None,self.M*self.pmax)
        scale=self.alpha or F(1)
        x=[min(c,max(F(),scale*rational(v/float(scale))))
           for c,v in zip(self.cap,res.x[:self.k])]
        # Repair roundoff with rational arithmetic before any score is certified.
        left=self.M*(self.pmax if exact_clean else 1)-sum(x)
        for i,c in enumerate(self.cap):
            if not left or (left>0 and not exact_clean):
                break
            shift=min(c-x[i],max(-x[i],left))
            x[i]+=shift
            left-=shift
        u=[max(F(),rational(-v)) for v in res.ineqlin.marginals[:self.n]]
        t=rational(-(res.eqlin.marginals[0] if exact_clean else res.ineqlin.marginals[-1]))
        if not exact_clean:
            t=max(F(),t) if self.M<=self.k else F()
        cert=dict(x=list(map(str,x)),u=list(map(str,u)),t=str(t))
        summary=self.verify(cert,exact_clean)
        if summary['gap']>1.e-8:
            raise ArithmeticError(summary)
        return dict(summary=summary,certificate=cert)

    def subsets(self,p):
        """Independent full LP (2), only for tiny alphabets in the tests."""
        p=F(p)
        if not 0<=p<=self.pmax:
            raise ValueError('Infeasible clean probability')
        lengths=range(min(self.M,self.k)+1)
        count=0
        for r in lengths:
            count+=comb(self.k,r)
            if count>5000:
                raise ValueError('For small tests only')
        centres=[s for r in lengths for s in combinations(range(self.k),r)]
        gains=[sum(self.diagonal[i] for i in c) for c in centres]
        rvar=len(centres)
        rows=[{} for _ in range(self.n+self.k)]
        limits=[self.alpha]*self.n+self.cap
        for h,c in enumerate(centres):
            for i in c:
                rows[i][h]=1
                rows[self.n+i][h]=1
            others={j for i in c for j in self.rows[i] if j not in c}
            for j in sorted(others):
                val=max(self.rows[i].get(j,F()) for i in c)
                idx=len(gains)
                gains.append(val)
                rows.append({h:-1,idx:1})
                limits.append(0)
                rows[j][idx]=1
        rows.append({i:1 for i in range(rvar)})  # unused mass belongs to the empty set
        limits.append(1)
        res=cost(gains,(0,None),rows,limits,len(gains),
                 {i:len(c) for i,c in enumerate(centres)},p*self.M)
        return -res.fun/self.M
