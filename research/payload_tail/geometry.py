"""Exact one-dimensional dictionary comparisons for M=16+1 marks."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from research.payload_theory.simulation import Grid, half_normal
from research.payload_tail.readers import M

BOOKS = ("independent", "pairs_plus_one", "simplex")


@lru_cache(maxsize=1)
def simplex_grid():
    return Grid()


def threshold(code, alpha):
    if code == "independent":
        return -ndtri(-np.expm1(np.log1p(-alpha)/M))
    if code == "pairs_plus_one":
        return brentq(lambda z: ndtr(z) * half_normal(z)**8 - (1-alpha), 0, 9)
    if code == "simplex":
        return simplex_grid().threshold(M, alpha, "simplex")
    raise ValueError("unrecognized geometry")


def correct(z, code):
    z = np.asarray(z)
    if code == "independent":
        return ndtr(z)**(M-1)
    if code == "pairs_plus_one":
        h = half_normal(z)
        return (16 * ndtr(z)*h**7 + h**8)/M
    if code == "simplex":
        return simplex_grid().indicator(z, M, "simplex")
    raise ValueError("unrecognized geometry")


def accepted(z, code, alpha):
    z = np.asarray(z)
    cut = threshold(code, alpha)
    if code == "independent":
        return np.where(z > cut, 1., 1-ndtr(cut)**(M-1))
    if code == "pairs_plus_one":
        x = half_normal(cut)
        no_pair = (np.abs(z) <= cut) * x**7 * ndtr(cut)
        no_single = (z <= cut) * x**8
        return 1-(16*no_pair+no_single)/M
    if code == "simplex":
        return simplex_grid().conditional(z, M, alpha, "simplex")[1]
    raise ValueError("unrecognized geometry")


def joint(z, code, alpha):
    return correct(z, code) * (z > threshold(code, alpha))


def samples(rng, n, code):
    z = rng.standard_normal((n, M))
    if code == "independent":
        return z
    if code == "simplex":
        return (z - z.mean(axis=1, keepdims=True)) * np.sqrt(M/(M-1))
    if code == "pairs_plus_one":
        z[:, 8:16] = -z[:, :8]
        return z
    raise ValueError("unrecognized geometry")
