"""Upper envelopes for the three Gaussian tests on S59's fixed graph."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
from time import process_time

import numpy as np
from scipy.special import ndtri

from .experiment import ALPHAS, SEEDS, TRIALS, collect
from .kernel import Batch, GRID, HARMONICS, rho


HERE=Path(__file__).parent
NAMES=('constant','residual','harmonic')
INTERVALS=4096


def joint_bounds(correlation,threshold,intervals=INTERVALS):
    """Lower/right and upper/left sums of the decreasing sector integral.

    Bounds are analytic for exact arithmetic, not interval-rounded floats.
    """
    if threshold<0:
        raise ValueError('Nonnegative threshold required')
    correlation=np.clip(np.asarray(correlation,dtype=float),-1,1)
    lo=np.arccos(correlation)/2
    step=(np.pi/2-lo)/intervals
    lower=np.empty_like(lo)
    upper=np.empty_like(lo)
    for i in range(0,len(lo),32):
        sl=slice(i,i+32)
        t=lo[sl,None]+step[sl,None]*np.arange(intervals)
        val=np.exp(-.5*threshold**2/np.cos(t)**2)*step[sl,None]/np.pi
        lower[sl]=val[:,1:].sum(axis=1)
        upper[sl]=lower[sl]+val[:,0]
    return lower,upper


def shape(layout):
    k=layout.k
    w=np.zeros((k,k))
    for i,rr in enumerate(layout.neighbours):
        ix=rr[rr>=0]
        if not len(ix):
            raise ValueError('Isolated path')
        w[i,ix]=1./len(ix)
    return w


def pairs(layout,w):
    out={}
    k=layout.k
    graphs={'regroup':w,'de':np.eye(k)}
    for name in NAMES:
        out[name]={}
        for mode,weight in graphs.items():
            i,j=np.nonzero(weight)
            weights=weight[i,j]
            j=j if mode=='regroup' else k+j
            if name=='harmonic':
                a=layout.proj.wave
                correlations=np.einsum('ij,ij->i',a[i],a[j])
            else:
                correlations=np.array([rho(layout.cuts[x],layout.cuts[y],name)
                                       for x,y in zip(i,j)])
            out[name][mode]={}
            for alpha in ALPHAS:
                left,right=joint_bounds(correlations,ndtri(1-alpha))
                out[name][mode][str(alpha)]=[float(weights@left),float(weights@right)]
    return out


def oracle(layout,w,seed,batch=32):
    """For each key choose the accepted path with most accepted neighbours."""
    rng=np.random.default_rng([59001,layout.doc,seed])
    phase=np.random.default_rng([59003,layout.doc,seed])
    k=layout.k
    proj=Batch(layout.cuts[:2*k])
    fields=('clean','regroup','de','regroup_all')
    total={str(a):{name:np.zeros(len(fields)) for name in NAMES} for a in ALPHAS}
    for lo in range(0,TRIALS,batch):
        n=min(batch,TRIALS-lo)
        g=rng.normal(size=(n,GRID,GRID))
        h=phase.normal(size=(n,2*HARMONICS))
        raw,pure=proj.score(g)
        signals=(raw,pure,h@proj.wave.T)
        for a in ALPHAS:
            for name,signal in zip(NAMES,signals):
                hits=signal>=ndtri(1-a)
                clean=hits[:,:k]
                both=clean&hits[:,k:]
                best=((clean@w.T)*clean).max(axis=1)
                total[str(a)][name]+=[clean.any(axis=1).sum(),best.sum(),
                                      both.any(axis=1).sum(),(best>1-1.e-10).sum()]
    return {s:{key:dict(zip(fields,vals.tolist())) for key,vals in modes.items()}
            for s,modes in total.items()}


def run(doc):
    layout=collect(doc)
    w=shape(layout)
    envelope=pairs(layout,w)
    seeds=[oracle(layout,w,s) for s in SEEDS]
    old=json.loads((HERE/'scores.json').read_text())['docs'][str(doc)]['total']
    total={}
    for s in seeds[0]:
        total[s]={}
        for mode,results in seeds[0][s].items():
            stats={k:sum(r[s][mode][k] for r in seeds) for k in results}
            base=old[s][mode]
            assert stats['clean']==base['en']
            assert stats['regroup']+1.e-8>=base['regroup_avg']
            assert stats['de']>=base['both']
            print(doc,s,mode,dict((k,round(v/(TRIALS*len(SEEDS)),6)) for k,v in stats.items()),
                  'bound',envelope[mode]['regroup'][s],envelope[mode]['de'][s])
            total[s][mode]=stats
    return dict(bounds=envelope,total=total,per_seed=seeds)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'gauss_cap.json')
    args=parser.parse_args()
    t=process_time()
    result=dict(intervals=INTERVALS,trials=TRIALS,seeds=SEEDS,docs={i:run(i) for i in (3,15)})
    print('CPU',process_time()-t,'KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
