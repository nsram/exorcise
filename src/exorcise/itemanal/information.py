"""Experimental information-theoretic beta from N. Sriram's BETA.PAS."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .._validation import _as_float_matrix, item_names


def _entropy(counts: np.ndarray) -> float:
    """Shannon entropy in nats for observed category counts."""
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())


def _mutual_information(a: np.ndarray, b: np.ndarray, ha: float, hb: float) -> float:
    """Use only observed pairs, avoiding a dense product of category counts."""
    # The codes are consecutive integers, so this encoding is one-to-one.
    _, counts = np.unique(a * (int(b.max()) + 1) + b, return_counts=True)
    return max(0.0, ha + hb - _entropy(counts))


def information_beta(
    df: pd.DataFrame, items: Sequence[str] | None = None, *, return_information: bool = True
) -> dict:
    """Calculate experimental beta on rows complete across all selected items.

    The diagonal contains item entropies. Each off-diagonal entry is mutual
    information in nats. beta = k/(k-1) times one minus trace / matrix sum.
    Category labels must be integers. Reversing a key preserves this statistic.
    Finite samples can produce a high baseline even under independence. Do not
    interpret this statistic as a reliability coefficient.

    Set return_information=False to skip matrix allocation. The default keeps
    the original six-decimal matrix in the return value. An undefined estimate
    is NaN with an explanatory reason. Constant items contribute zero entropy.
    """
    if not isinstance(return_information, bool):
        raise ValueError("return_information must be a boolean")
    names = item_names(df.columns if items is None else items)
    x = _as_float_matrix(df, names)
    if np.any((x % 1 != 0) & ~np.isnan(x)):
        raise ValueError("beta requires integer category codes")
    x = x[~np.isnan(x).any(axis=1)]
    n, k = x.shape
    result = dict(beta=float("nan"), n_used=n, items=names, experimental=True)
    if n == 0 or k < 2:
        result["reason"] = "no complete rows" if n == 0 else "at least two items required"
        if return_information:
            result["information"] = None
        return result
    codes, entropies = [], []
    for column in x.T:
        _, inverse, counts = np.unique(column, return_inverse=True, return_counts=True)
        codes.append(inverse.astype(np.int64, copy=False).ravel())
        entropies.append(_entropy(counts))
    info = np.diag(entropies) if return_information else None
    off_diagonal = 0.0
    for i in range(k):
        for j in range(i):
            value = _mutual_information(codes[i], codes[j], entropies[i], entropies[j])
            off_diagonal += 2 * value
            if info is not None:
                info[i, j] = info[j, i] = value
    total = sum(entropies) + off_diagonal
    if total > 0:
        result["beta"] = k / (k - 1) * off_diagonal / total
    else:
        result["reason"] = "all items are constant"
    if info is not None:
        result["information"] = info.round(6).tolist()
    return result
