"""Numerical routines for chi-square distances and their reference distribution."""

from __future__ import annotations

import math

import numpy as np


def _gamma_upper(a: float, x: float) -> float:
    if math.isnan(x):
        return math.nan
    if x <= 0:
        return 1.0
    if x == math.inf:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - gln)
    b, c, d = x + 1 - a, 1e300, 1 / (x + 1 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution (stdlib only)."""
    if df < 1:
        raise ValueError("df must be positive")
    return _gamma_upper(df / 2.0, x / 2.0)


def chi2_ppf(q: float, df: int) -> float:
    """Chi-square quantile by bisection (stdlib only). chi2_ppf(.999, 6) ~ 22.458."""
    if not 0 < q < 1 or df < 1:
        raise ValueError("Expected 0 < q < 1 and positive df")
    lo, hi = 0.0, max(1.0, df * 10.0 + 100)
    for _ in range(200):
        mid = (lo + hi) / 2
        if chi2_sf(mid, df) > 1 - q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def chi2_sf_vec(x: np.ndarray, df: int) -> np.ndarray:
    """Evaluate finite distances without clipping the statistic or truncating the tail."""
    x = np.asarray(x, dtype=float)
    return np.fromiter((chi2_sf(v, df) for v in x.flat), dtype=float, count=x.size).reshape(x.shape)


def _mahal_d2(X: np.ndarray):
    """Squared Mahalanobis distance: complete cases only; mean
    and covariance (ddof=1) from complete cases; SVD pseudo-inverse."""
    d2 = np.full(X.shape[0], np.nan)
    cc = ~np.isnan(X).any(1)
    Z = X[cc]
    if Z.shape[0] < max(2, X.shape[1]):
        return d2
    mu = Z.mean(0)
    D = Z - mu
    S = D.T @ D / (Z.shape[0] - 1)
    u, sv, vh = np.linalg.svd(S, full_matrices=False, hermitian=True)
    eps = np.finfo(float).eps
    thr = 0.0 if sv[-1] > eps * sv[0] else eps * max(S.shape) * sv[0]
    inv = np.zeros_like(sv)
    np.divide(1.0, sv, out=inv, where=sv > thr)
    Si = (vh.T * inv) @ u.T
    d2[cc] = np.maximum(np.einsum("ij,ij->i", D @ Si, D), 0.0)
    return d2
