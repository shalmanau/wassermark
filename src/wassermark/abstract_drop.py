"""S86. Four bits via up to three omissions, compatible with abstract_blind.decode."""
from itertools import combinations
import numpy as np
from .abstract_blind import _directions, _integer, _margins, _setup
from .abstract_dense import _costs


def encode(source: list[str], vectors, value, seed=2039) -> tuple[int,...]:
    """Prefer correct blind decoding, adequate margin, then low editorial cost.

    A candidate is always returned. Verify with abstract_blind.decode after
    reassembling the text. Publication and editorial approval are separate.
    """
    x,sizes,seed = _setup(vectors,4,seed)
    value = _integer(value,'value')
    n = len(source)
    if n != len(x) or not 5 <= n <= 40 or not all(isinstance(s,str) and s.strip() for s in source):
        raise ValueError('Нужно 5–40 предложений и по одному вектору для каждого.')
    if not 0 <= value < 16:
        raise ValueError('Нужно число от 0 до 15.')
    prices,gaps = _costs(source)

    def cost(omit):
        start = prev = omit[0]
        penalty = 0
        for i in omit:
            penalty += prices[i]
            if i > prev + 1:
                penalty += gaps[start,prev+1]
                start = i
            prev = i
        return penalty + gaps[start,prev+1]

    best = None
    gram = x @ x.T
    total = gram.sum()
    mass = gram.sum(axis=1)
    for count in (1,2,3):
        k = n-count
        omitted = list(combinations(range(1,n),count))
        ids = np.array([[i for i in range(n) if i not in row] for row in omitted])
        g = _directions(k, x.shape[1], sizes, seed)
        contrib = (x - x[0]) @ g.transpose(0,2,1)
        scores = contrib[np.arange(k),ids].sum(axis=1)
        margin,_ = _margins(scores,sizes,value)
        # E[projection^2] = (k - ||sum retained unit vectors||^2 / k) / (k-1).
        ix = np.array(omitted)
        norm2 = total - 2*mass[ix].sum(axis=1) + gram[ix[:,:,None],ix[:,None,:]].sum(axis=(1,2))
        sd = np.sqrt(np.maximum(1e-12,(k - norm2/k)/(k-1)))
        rank = np.minimum(1.4,margin/sd) - np.array([cost(o) for o in omitted])/700.
        valid = margin > 1e-12
        if valid.any():
            rank[~valid] = -np.inf
        i = int(rank.argmax())
        item = bool(valid[i]),float(rank[i]),tuple(map(int,ids[i]))
        if best is None or item[:2] > best[:2]:
            best = item
    return best[2]
