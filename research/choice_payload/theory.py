"""Finite S3a oracle over all four-by-four binary observation tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def signs(n):
    return (((np.arange(1 << n)[:, None] >> np.arange(n)) & 1)*2-1).astype(np.int16)


def balanced():
    x = signs(16).reshape(-1, 4, 4)
    return x[(x.sum(-1) == 0).all(-1) & (x.sum(-2) == 0).all(-1)]


def values(x, possible):
    objectives = x.reshape(-1, 16) @ possible.reshape(-1, 16).T
    return (16-objectives.max(axis=1))//2


def histogram(m):
    return {str(k): int(n) for k, n in enumerate(np.bincount(m)) if n}


def analyse():
    x = signs(16).reshape(-1, 4, 4)
    p = balanced()
    u = signs(4)
    products = (u[:, None, :, None]*u[None, :, None, :]).reshape(-1, 4, 4)
    miss = values(x, p)
    xor_miss = values(products, p)
    rows = (np.abs(x.sum(axis=2))//2).sum(axis=1)
    cols = (np.abs(x.sum(axis=1))//2).sum(axis=1)
    assert np.all(miss >= np.maximum(rows, cols))
    assert np.all(miss <= 8)
    assert np.all((p.sum(-1) == 0) & (p.sum(-2) == 0))
    assert len(p) == 90
    win = float(1 - miss.mean()/16)
    xor = float(1 - xor_miss.mean()/16)
    row_bound = float(1 - rows.mean()/16)
    assert row_bound == .8125 and win <= row_bound
    assert xor == .5+.5*(2*row_bound-1)**2
    flat = float(1 - np.abs(x.sum(axis=(1, 2))).mean()/32)
    return dict(n_possible=len(p), independent_tables=len(x), xor_tables=len(products),
                miss_independent=histogram(miss), miss_xor=histogram(xor_miss),
                acc_independent=win, acc_xor=xor, advantage=win-xor, acc_flat_sign=flat,
                upper_iid_any_decoder=row_bound,
                max_row_col_histogram=histogram(np.maximum(rows, cols)),
                extra_miss=histogram(miss-np.maximum(rows, cols)), test_on_data=win-xor >= .02)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    result = analyse()
    p.parse_args().out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)
