"""Transfer and matched semantic metric controls, fitted without test-time anchors."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


def normalize(values):
    z = np.asarray(values, dtype=float)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite representation")
    size = np.linalg.norm(z, axis=-1, keepdims=True)
    unit = np.divide(z, size, out=np.zeros_like(z), where=size > 0)
    unit[..., 0] += (size[..., 0] == 0)
    return unit


def center_pool(v):
    return v - v.mean(axis=1, keepdims=True)


def tensor_sketch(values, degree, seed):
    """Signed CountSketch per factor with a circular convolution over factors."""
    x = np.asarray(values, dtype=float)
    d = x.shape[-1]
    flat = x.reshape(-1, d)
    rng = np.random.default_rng(seed)
    spec = np.ones((len(flat), d // 2 + 1), dtype=np.complex128)
    for _ in range(degree):
        bucket = rng.integers(d, size=d)
        signs = 2 * rng.integers(2, size=d) - 1
        table = np.zeros_like(flat)
        np.add.at(table, (slice(None), bucket), flat * signs)
        spec *= np.fft.rfft(table, axis=1)
    return np.fft.irfft(spec, n=d, axis=1).reshape(x.shape)


@dataclass(frozen=True)
class Metric:
    name: str
    mean: np.ndarray | None = None
    weight: np.ndarray | None = None
    degree: int | None = None

    def before_norm(self, values):
        if self.degree is not None:
            return tensor_sketch(values, self.degree, 58200 + self.degree)
        if self.weight is None:
            return values
        return (values - self.mean) @ self.weight

    def __call__(self, values):
        return normalize(self.before_norm(values))


def symmetric(matrix):
    return (matrix + matrix.T) / 2


def inner(x, y):
    """Mean within-panel contrast S(X,Y)."""
    return float((center_pool(x) * center_pool(y)).sum(axis=-1).mean())


def moment_error(metric, x, y):
    tx, ty = metric.before_norm(x), metric.before_norm(y)
    nx, ny = (np.linalg.norm(t, axis=-1) for t in (tx, ty))
    bx, by = (float(np.sqrt((n*n).mean())) for n in (nx, ny))
    dx, dy = (float(np.sqrt(((n-1)**2).mean())) for n in (nx, ny))
    a, b = inner(tx, ty), inner(normalize(tx), normalize(ty))
    bound = min(dx + bx * dy, dy + by * dx)
    if abs(b - a) > bound + 1e-8:
        raise ArithmeticError("normalization error exceeds the proven bound")
    return {
        "rms_en": bx, "rms_de": by, "delta_en": dx, "delta_de": dy,
        "before": a, "actual": b, "absolute_gap": abs(b-a), "bound": bound,
    }


def fit(x, y, rank=64):
    x, y = normalize(x), normalize(y)
    n, k, d = x.shape
    if y.shape != x.shape or not 1 <= rank <= d or k < 2:
        raise ValueError("need matching panels with multiple candidates and a valid rank")
    mu = .5 * (x.mean(axis=(0, 1)) + y.mean(axis=(0, 1)))
    r, s = x-mu, y-mu

    def cross(a, b):
        return symmetric(a.reshape(-1, d).T @ b.reshape(-1, d)) / (n*k)

    cov = .5 * (cross(r, r) + cross(s, s))
    ridge = np.trace(cov) / d
    if ridge <= 0:
        raise ValueError("training panel has zero variance")
    reg = cov + ridge * np.eye(d)
    scale, axes = eigh(reg, driver="evd")
    root = symmetric((axes / np.sqrt(scale)) @ axes.T)
    models = {
        "raw": Metric("raw"),
        "whiten": Metric("whiten", mu, root / np.sqrt(d)),
        "degree2": Metric("degree2", degree=2),
        "degree8": Metric("degree8", degree=8),
    }
    diagnosis = {"ridge": ridge, "rank": rank, "fit_groups": n}
    for name, criterion in [
        ("transfer", cross(center_pool(r), center_pool(s))),
        ("paired", cross(r, s)),
    ]:
        spectrum, basis = eigh(symmetric(root @ criterion @ root), driver="evd")
        a = root @ basis[:, -rank:]
        orth_error = float(np.max(np.abs(a.T @ reg @ a - np.eye(rank))))
        if orth_error > 1e-8:
            raise ArithmeticError("spectral normalization failed")
        u, sing, _ = np.linalg.svd(a, full_matrices=False)
        weight = symmetric((u * sing) @ u.T) / np.sqrt(rank)
        if np.max(np.abs(weight @ weight.T - a @ a.T / rank)) > 1e-8:
            raise ArithmeticError("symmetric embedding changes dot products")
        models[name] = Metric(name, mu.copy(), weight)
        diagnosis[name] = {
            "orth_error": orth_error,
            "smallest_retained": float(spectrum[-rank]),
            "largest": float(spectrum[-1]),
            "objective": float(spectrum[-rank:].mean()),
            "spectral_gap": None if rank == d else float(spectrum[-rank] - spectrum[-rank-1]),
        }
    check = moment_error(models["transfer"], x, y)
    if abs(check["before"] - diagnosis["transfer"]["objective"]) > 1e-8:
        raise ArithmeticError("spectral objective disagrees with unnormalized transfer")
    if (check["rms_en"]**2 + check["rms_de"]**2) / 2 > 1 + 1e-8:
        raise ArithmeticError("training RMS condition failed")
    diagnosis["normalization"] = check
    return models, diagnosis

