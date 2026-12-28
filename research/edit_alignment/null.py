"""Independent exponential null simulation, not empirical fixed-key accuracy."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaincc
from wassermark.exp_scan import peak_sums, scan_sf


def run(output, count=100000):
    rng=np.random.default_rng(8129)
    results=[]
    for m in (1,2,7,30,128):
        thresholds=[brentq(lambda z:float(scan_sf(m,z))-a,1.e-6,5*m+23) for a in (.01,.001)]
        peaks=[]
        same=[]
        for i in range(0,count,2000):
            a,b=rng.exponential(size=(2,min(count-i,2000),m))
            peaks.append(peak_sums(a,b))
            same.append(peak_sums(a,a))
        for alpha,t in zip((.01,.001),thresholds,strict=True):
            obs=int(np.count_nonzero(np.concatenate(peaks)>=t))
            std=(obs-alpha*count)/np.sqrt(alpha*(1-alpha)*count)
            common=int(np.count_nonzero(np.concatenate(same)>=t))
            results.append(dict(m=m,n=count,alpha=alpha,t=t,independent=obs,
                        standardized=float(std),all_shared=common,shared_theory=float(gammaincc(m,t))))
            print(m,alpha,obs,common,round(std,3),flush=True)
    output.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    assert all(abs(r['standardized'])<4 for r in results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    run(**vars(p.parse_args()))
