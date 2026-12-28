"""S14c. One common linear bit, selected only from the frozen S11 histogram."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from research.local_reliability.score import pava, table
from .information import TRAIN, partitions

MASKS = range(1,32)
RATES = (0.,.05,.10,.25)
SEED = 55741
A = math.log2(2/.01)
D = 12+math.log2(3/.001)
TARGET = A/(A+D)
PARITY = np.array([[(v & m).bit_count()%2 for v in range(32)] for m in MASKS])
SIGNED = (-1.)**PARITY


def density(histogram):
    return np.array([pava(h+2.)*32/(h.sum()+64.) for h in histogram])


def check(mask):
    if mask not in MASKS:
        raise ValueError('a nonzero five-bit mask is required')


def averaged_weights(f,mask):
    check(mask)
    bucket = PARITY[mask-1]
    means = [f[bucket == i].mean() for i in (0,1)]
    return table(np.asarray(means)[bucket])


def information(histogram):
    v = density(histogram)
    weights = histogram.sum(axis=1)/histogram.sum()
    # With uniform replacement noise the 31 signed means shrink by (1-r).
    f = 1.+(v[None,:,:]-1.)*(1.-np.array(RATES)[:,None,None])
    full = np.mean(f*np.log2(f),axis=2)
    corr = f@SIGNED.T/32
    common = ((1.-corr)*np.log2(1.-corr)+(1.+corr)*np.log2(1.+corr))/2
    total = full@weights
    pooled = np.einsum('rgu,g->ru',common,weights)
    fraction = pooled/total[:,None]
    error = np.max(np.abs(fraction-TARGET),axis=0)
    if np.min(full[:,:,None]-common) < -1e-14:
        raise ArithmeticError('negative residual KL')
    best = min(MASKS,key=lambda u:(error[u-1],max(fraction[:,u-1]),u))
    return best,total,pooled,fraction,error


def estimate():
    raw = TRAIN.read_bytes()
    hist = np.array(json.loads(raw)['counts'],dtype=np.int64)
    best,total,pooled,fraction,error = information(hist)
    ref = partitions(1)
    if abs(ref['fraction']-fraction[0,15]) > 1e-12:
        raise ArithmeticError('high-bit split mismatch')
    rng = np.random.default_rng(SEED)
    wins = Counter()
    for _ in range(512):
        alt = np.stack([rng.multinomial(h.sum(),h/h.sum()) for h in hist])
        wins[information(alt)[0]] += 1
    rows = {str(m):dict(common=pooled[:,m-1].tolist(),rest=(total-pooled[:,m-1]).tolist(),
                        fraction=fraction[:,m-1].tolist(),risk=float(error[m-1]),repeats=wins[m])
            for m in MASKS}
    return dict(train_sha256=hashlib.sha256(raw).hexdigest(),rates=RATES,
                total=total.tolist(),target=TARGET,selected=best,
                eligible=bool(error[best-1] <= .14),seed=SEED,masks=rows)


if __name__ == '__main__':
    data = estimate()
    path = Path(__file__).with_name('parity_choice.json')
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print('selected',data['selected'],'proceed',data['eligible'],'target',round(TARGET,4))
    for k in sorted(MASKS,key=lambda u:-data['masks'][str(u)]['fraction'][0])[:8]:
        info = data['masks'][str(k)]
        print(k,info['repeats'],np.round(info['fraction'],4),round(info['risk'],5))
