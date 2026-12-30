from collections import defaultdict
from itertools import product

import numpy as np

from .codec import _number
from .mix import SCALE,gain,gaps,matrix,peak
from .test_codec import toy


def test_mix():
    for seed in range(5):
        rows=toy(seed=seed)
        table=matrix(rows,5)
        for phase in range(5):
            direct=defaultdict(list)
            for path in product(*rows):
                if sum(x.edits for x in path)>5:
                    continue
                seq=tuple(w for v in path for w in v.seq)
                direct[len(seq),seq[4+phase::5]].append(
                    sum(_number(79041,"weak",j,w)%SCALE for j,w in enumerate(seq)
                        if j<4+phase or (j-4-phase)%5))
            expected=sorted(y-x for vals in direct.values() for x,y in
                            zip(sorted(vals),sorted(vals)[1:]) if x!=y)
            n,d=gaps(*table,phase)
            assert n==len(direct)
            assert sorted(d.tolist())==expected


def test_peak():
    rng=np.random.default_rng(59)
    for n in (1,4,10,99):
        for j in (1,3,7):
            d=rng.integers(1,SCALE,n,dtype=np.int32)
            _,ratio=peak(j,d)
            assert ratio==max([1]+[gain(j,d,int(x)) for x in d])
            assert (ratio>1)==(sum(map(int,d))>2*SCALE*j)
