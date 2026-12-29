"""Independent finite LP checks and numerical S15 examples. One CPU thread."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog, minimize_scalar, minimize, brentq
from scipy.special import digamma, exp1

from .coupling import (
    CONTINUOUS_LIMIT, discrete_dual, extremal, fisher_dual, gumbel_mean, slot,
    tails, threshold_plan,
)
from wassermark.walsh_clock import WEIGHTS


def direct_lp(p,beta):
    n = len(p)
    rows = np.array(list(itertools.product([0,1],repeat=n)))
    prob = np.prod(np.where(rows==1,1-beta,beta),axis=1)
    a = np.vstack((np.kron(np.eye(len(rows)),np.ones(n)),np.tile(np.eye(n),(1,len(rows)))))
    result = linprog(-rows.ravel(),A_eq=a,b_eq=np.r_[prob,p],bounds=(0,None),method="highs",
                     options=dict(primal_feasibility_tolerance=1.e-10,
                                  dual_feasibility_tolerance=1.e-10))
    if not result.success:
        raise ArithmeticError(result.message)
    return -result.fun


def gains(p):
    p = np.sort(np.asarray(p))[::-1]
    if len(p)==1:
        return 0.,0.

    def obj(y):
        d,selection = fisher_dual(p,np.r_[0.,y])
        return d,selection[1:]-p[1:]

    v = np.log(-np.expm1(-2*p))
    opt = minimize(obj,v[1:]-v[0],jac=True,method="L-BFGS-B",bounds=[(None,0)]*(len(p)-1),
                   options={"ftol":1.e-15,"gtol":1.e-11,"maxiter":500})
    value,law = fisher_dual(p,np.r_[0.,opt.x])
    return value-gumbel_mean(p),float(np.abs(law-p).max())


def rare(a):
    x = brentq(lambda x:-np.expm1(-x)/x-a,1.e-10,1/a+1)
    return float(a+exp1(x)+a*(np.log(x)-digamma(1+1/a))+(1-a)*np.log(1-a))


def run():
    rng = np.random.default_rng(550931)
    lp_err,sample_err,quad_err,disc_err,binary_err,st_err = ([] for _ in range(6))
    maximum = {}
    counts = dict(lp=0,plan=0,continuous=0,discrete=0)
    largest = None
    for n in (1,2,3,4,5,6,7,8,16,32,64):
        for beta in (.25,.5,.75,.9,.95,31/32):
            q0 = extremal(n,beta)
            b0,o0 = tails(q0,beta)
            cases = [np.full(n,1/n),q0]
            if n>1:
                cases.append(np.r_[.9,np.full(n-1,.1/(n-1))])
            cases.extend(rng.dirichlet(np.full(n,a)) for a in (.25,1.,2.))
            for p in cases:
                b,o = tails(p,beta)
                plan = threshold_plan(p,beta)
                sample_err.append(abs(plan.expected()-p).max())
                counts["plan"] += 1
                assert -1.e-12<=o-b<=o0-b0+1.e-12
                if n<=7:
                    lp_err.append(abs(direct_lp(p,beta)-o))
                    counts["lp"] += 1
                if n<=4:
                    table = np.array([0.,1.,1.,5.])
                    shifts = np.log(p)
                    direct = np.mean([np.max(np.asarray(x)+shifts)
                                      for x in itertools.product(table,repeat=n)])-p@shifts
                    disc_err.append(abs(direct-discrete_dual(p,table,shifts)))
                    counts["discrete"] += 1
                if n<=8:
                    c = -np.expm1(-2*p)
                    c /= c.max()
                    exact = quad(lambda t:(1.-np.prod(1.-c*t))/t,0.,1.)[0]-p@np.log(c)
                    quad_err.append(abs(fisher_dual(p,np.log(c))[0]-exact))
                gap,err = gains(p)
                counts["continuous"] += 1
                st_err.append(err)
                assert -1.e-9 <= gap <= CONTINUOUS_LIMIT + 1.e-9
                values = slot(p,WEIGHTS)
                assert gap <= values["continuous_extra"]+1.e-7
                if n==2:
                    v = p.min()
                    binary_err.append(abs(1+v*(1-np.log(2*v))-gumbel_mean(p)-gap))
                if largest is None or gap>largest["gap"]:
                    largest = dict(gap=gap,law_error=err,weights=p.tolist())

    for n in (2,4,8,16,32,64,128,256,512):
        def fn(b):
            standard,opt = tails(extremal(n,b),b)
            return standard-opt
        # A local scalar search in the useful high-beta region. No global proof required.
        best = minimize_scalar(fn,method="bounded",bounds=(max(.5,np.exp(-670/n)),.999999),
                               options={"xatol":1e-12})
        maximum[n] = dict(beta=float(best.x),gap=float(-best.fun),
                          exact_at_31_32=float(-fn(31/32)))

    control = {}
    for n in (2,4,8,16,32,64,128,256):
        a = .65020330857
        p = np.r_[a,np.full(n-1,(1-a)/(n-1))]
        x = brentq(lambda x:quad(lambda t:(1-x*t/(n-1))**(n-1),0.,1.)[0]-a,0.,n-1)
        c = np.r_[1.,np.full(n-1,x/(n-1))]
        m,probs = fisher_dual(p,np.log(c))
        control[n] = dict(gap=m-gumbel_mean(p),law_error=float(np.max(abs(probs-p))))

    assert max(lp_err)<2.e-8 and max(sample_err)<1.e-11
    assert max(binary_err)<1.e-10 and max(quad_err)<1.e-10 and max(disc_err)<1.e-10
    eta = minimize_scalar(lambda a:-rare(a),bounds=(.53,.99),method="bounded",
                          options={"xatol":1.e-12})
    return dict(seed=550931,counts=counts,max_lp_error=max(lp_err),
                max_assignment_error=max(sample_err),max_poly_error=max(quad_err),
                max_discrete_error=max(disc_err),max_binary_error=max(binary_err),
                max_numeric_solver_law_error=max(st_err),largest_numeric_dual=largest,
                tails=maximum,cloud=control,limit=dict(a=eta.x,gap=-eta.fun))


if __name__ == "__main__":
    result = run()
    Path(__file__).with_name("simulate.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in result.items() if not isinstance(v,dict)})
    print(result["cloud"][64],result["tails"][64],result["limit"])
