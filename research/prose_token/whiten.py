"""One fixed P2c transformation. Do not select its strength on validation data."""
import argparse
from pathlib import Path

import numpy as np


def normalize(x, y, design_x, design_y, freq_x, freq_y):
    def second_moment(data):
        norm = np.linalg.norm(data, axis=1)
        valid = norm > 0
        z = data[valid]/norm[valid, None]
        return z.T@z / len(z)
    def rescale(feats, freq):
        scale = np.sqrt(np.average((feats**2).sum(axis=1), weights=freq))
        # fit.py divides both arrays by sqrt(rank) when writing its result.
        return feats * (np.sqrt(feats.shape[1])/scale)
    rank = x.shape[1]
    for _ in range(3):
        c = (second_moment(design_x@x) + second_moment(design_y@y))*.5
        d, q = np.linalg.eigh(c*rank+np.eye(rank)*.01)
        v = (q/np.sqrt(d))@q.T
        x, y = x@v, y@v
    return rescale(x, freq_x), rescale(y, freq_y)


if __name__ == "__main__":
    from research.prose_token.fit import train
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "tokenizer", "table", "report"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    args.whiten = True
    train(args)
