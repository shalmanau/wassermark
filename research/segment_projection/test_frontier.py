from fractions import Fraction as F
import json
from itertools import product

import numpy as np
from scipy.special import ndtri,ndtr
from scipy.integrate import quad

from .frontier import analyse, known
from .gauss_cap import HERE, joint_bounds
from .word_cap import run, ideal, WIDTHS, LEVELS


def test_reconstruct_certificates():
    saved=json.loads((HERE/'frontier.json').read_text())
    for doc in (3,15):
        reference=saved[str(doc)]
        check=analyse(known(doc),reference=reference)
        assert reference==check
        for by_level in check['levels'].values():
            for width in by_level.values():
                for law in width.values():
                    for case in ('best','clean'):
                        assert law[case]['upper']==law[case]['lower']
    assert saved['3']['levels']['1/100']['1']['free']['best']['lower']=='33237/143500'
    assert saved['15']['levels']['1/100']['1']['free']['best']['lower']=='2528717/18522000'


def test_one_word():
    saved=json.loads((HERE/'word_cap.json').read_text())
    assert json.loads(json.dumps(run(saved)))==saved
    for doc,(k,d) in enumerate([(8,1),(24,3),(12,1)],1):
        for name,val in saved['docs'][str(doc)]['channels'].items():
            trans=val['transitions']
            assert trans['failed_rows']==0
            assert trans['outside']==(0 if name=='internal' else k//2 if name=='merged' else 2*k)
            for a in LEVELS:
                for m in WIDTHS:
                    case=val['bounds']['levels'][str(a)][str(m)]
                    expected={'internal':k*a/(d+1),'mixed':k*a/2,'merged':k*a/2,'external':k*a}[name]
                    assert case['free']==case['uniform']
                    assert F(case['free']['best']['upper'])==F(case['free']['best']['lower'])==expected/m
                    assert F(case['free']['clean']['lower'])==(0 if name=='internal' else expected/m)


def test_gaussian_quadrature():
    vals=np.array([-1.,-.7,-.1,0.,.5,.9,1.])
    for a in (.01,.001):
        z=ndtri(1-a)
        lo,hi=joint_bounds(vals,z)
        ref=np.array([0. if r==-1. else a if r==1. else quad(
            lambda x:np.exp(-.5*x*x)*ndtr((r*x-z)/np.sqrt(1-r*r))/np.sqrt(2*np.pi),
            z,np.inf,epsabs=1.e-14)[0] for r in vals])
        assert (lo-1.e-12<=ref).all() and (hi+1.e-12>=ref).all()
        assert np.all(np.diff(hi)>=0)
        assert abs(ref[3]-a*a)<1.e-12


def test_perfect_and_shortened_thresholds():
    # Build small parity-check matrices over prime alphabets independently
    # and enumerate their distance-one error syndromes.
    for q in (2,3):
        for m,a,robust in product(WIDTHS,LEVELS,(False,True)):
            b=ideal(q,a,m,robust)
            assert q**b*a>=m*(1+(q-1)*b*robust)
            assert q**(b-1)*a<m*(1+(q-1)*(b-1)*robust)
            if not robust:
                continue
            s=next(j for j in range(10) if q**j>=1+b*(q-1))
            lines=[v for v in product(range(q),repeat=s)
                   if next((x for x in v if x),0)==1]
            lines.sort(key=lambda col:sum(x!=0 for x in col))
            assert len(lines)>=b>=s
            assert q**(b-s)>=m
            syndromes={tuple(scale*x%q for x in col)
                       for col in lines[:b] for scale in range(1,q)}
            assert len(syndromes)==b*(q-1) and (0,)*s not in syndromes
