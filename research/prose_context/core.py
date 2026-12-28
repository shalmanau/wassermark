"""Finite conditional mean alignment for contextual reading of prose (P1)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np
from scipy.linalg import helmert

EPS = 1e-8
BOUNDARY = re.compile(r'''[.!?…][»"'”’\)\]]* (?=[A-ZÄÖÜẞ0-9«"'“‘„])''')
EXCEPTION = re.compile(r"(?:^|[^\w])(?:[A-ZÄÖÜ]|Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St)\.$")


def split_text(text: str) -> tuple[str, ...]:
    """Read from a single plain string without metadata or a requested count."""
    text = " ".join(text.split())
    parts = []
    pos = 0
    for match in BOUNDARY.finditer(text):
        end = match.end() - 1
        if not EXCEPTION.search(text[max(0, end-10):end]):
            parts.append(text[pos:end])
            pos = end + 1
    if text[pos:]:
        parts.append(text[pos:])
    return tuple(parts)


def dot(a, b):
    return np.einsum("...d,...d->...", a, b)[..., None]


def unit(x, fallback=None):
    norms = np.sqrt(dot(x, x))
    return np.where(norms > EPS, x / np.maximum(norms, EPS),
                    0.0 if fallback is None else fallback)


def local(current, left, right, mode):
    """Timing and theory use the same normalized local feature."""
    if mode == "raw":
        return current
    if mode == "diff":
        return unit(current - left, current)
    if mode not in ("past", "two"):
        raise ValueError(mode)
    residual = current - dot(current, left) * left
    if mode == "two":
        second = unit(right - dot(right, left) * left)
        residual = residual - dot(residual, second) * second
    return unit(residual, current)


def read(y, mode):
    """Inputs (batch, observed_sentences, d) already normalized, in visible order."""
    if mode == "raw":
        return y
    zero = np.zeros_like(y[:, :1])
    left = np.concatenate((zero, y[:, :-1]), axis=1)
    right = np.concatenate((y[:, 1:], zero), axis=1)
    return local(y, left, right, mode)


def means(y, mode):
    """A[i, left_index, current_index, :] averaged over next, never renormalized."""
    n, k, d = y.shape
    summaries = np.empty((n, k, k, d), dtype=np.float64)
    zero = np.zeros((1, d))
    for i in range(n):
        prior = y[i-1] if i and mode != "raw" else zero
        after = y[i+1] if mode == "two" and i < n - 1 else zero
        vectors = local(y[i][None, :, None], prior[:, None, None], after[None, None], mode)
        summaries[i] = vectors.mean(axis=2)
    return summaries


@dataclass
class Frame:
    direction: np.ndarray
    complement: np.ndarray
    nuclear: np.ndarray


def polar(a) -> Frame:
    """Centered contraction from unnormalized conditional mean rows."""
    k = a.shape[-2]
    q = helmert(k, full=False).T
    # Subtract row zero to avoid a numerical direction for exactly identical rows.
    u, sigma, vt = np.linalg.svd(q.T @ (a - a[..., :1, :]), full_matrices=False)
    keep = sigma > np.maximum(1e-12, 1e-6 * sigma[..., :1])
    u = q @ (u * keep[..., None, :])
    direction = u @ vt
    complement = np.eye(k) - 1.0 / k - u @ u.swapaxes(-1, -2)
    return Frame(direction, complement, sigma.sum(axis=-1))


def choose(frame, key, noise):
    """Read the previous choice, select a phrase, and keep the original order."""
    batch, n, _ = key.shape
    idx = np.empty((batch, n), dtype=np.int64)
    previous = np.zeros(batch, dtype=np.int64)
    for i in range(n):
        # First contract with all possible histories, then gather the one seen.
        score = np.einsum("hjd,bd->bhj", frame.direction[i], key[:, i])
        score += np.einsum("hjk,bk->bhj", frame.complement[i], noise[:, i])
        previous = score[np.arange(batch), previous].argmax(axis=-1)
        idx[:, i] = previous
    return idx


def m_k(k):
    if k == 2:
        return 1 / math.sqrt(math.pi)
    if k == 4:
        return 6 * (0.25 + math.asin(1/3)/(2 * math.pi)) / math.sqrt(math.pi)
    raise ValueError("This pilot only uses K=2,4.")


def mean_score(frame, a):
    """Exact mean for a candidate-wise channel with the original segmentation."""
    n, k = a.shape[:2]
    scale = m_k(k) / ((k - 1) * math.sqrt(n))
    transfer = np.einsum("ihjd,ihjd->ih", frame.direction, a)
    return float(scale * transfer.mean(axis=1).sum())


def optimal_mean(a):
    n, k = a.shape[:2]
    return float(m_k(k) / ((k-1) * math.sqrt(n)) * polar(a).nuclear.mean(axis=1).sum())
