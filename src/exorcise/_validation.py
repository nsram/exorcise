"""Shared validation for item matrices, response keys and profile options."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
import pandas as pd


def item_names(items):
    """Preserve presentation order and reject ambiguous selections."""
    if isinstance(items, (str, bytes, set, frozenset)):
        raise ValueError("items must be an ordered sequence of column names")
    names = list(items)
    if not names or len(set(names)) != len(names):
        raise ValueError("items must be nonempty and unique")
    return names


def bounds(scale):
    if not isinstance(scale, (list, tuple, np.ndarray)) or np.ndim(scale) != 1 or len(scale) != 2:
        raise ValueError("scale must contain two bounds")
    lo, hi = scale
    if (
        any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) for v in scale)
        or lo >= hi
    ):
        raise ValueError("scale must have finite lower and upper bounds with lower < upper")
    return lo, hi


def _as_float_matrix(df, items, *, scale=None, allow_repeated=False):
    """Reject malformed responses. Missing values must be explicit."""
    names = list(items) if allow_repeated else item_names(items)
    if not isinstance(df, pd.DataFrame) or not df.columns.is_unique:
        raise ValueError("df must be a DataFrame with unique columns")
    missing = [n for n in names if n not in df.columns]
    if missing:
        raise ValueError(f"Unknown item columns {missing!r}")
    raw = df.loc[:, names]
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float, na_value=np.nan, copy=True)
    invalid = np.isinf(values) | (np.isnan(values) & raw.notna().to_numpy())
    if scale is not None:
        lo, hi = bounds(scale)
        invalid |= (values < lo) | (values > hi)
    if invalid.any():
        i, j = np.argwhere(invalid)[0]
        expected = "a finite number" if scale is None else f"a number in [{lo}, {hi}]"
        raise ValueError(
            f"Invalid answer at row {df.index[i]!r}, item {names[j]!r}: "
            f"{raw.iloc[i, j]!r}. Expected {expected} or missing."
        )
    return values


def _key_vector(key, items):
    if key is None:
        return np.ones(len(items), dtype=int)
    if isinstance(key, Mapping):
        if set(key) != set(items):
            raise ValueError("key must name exactly the selected items")
        values = [key[c] for c in items]
    else:
        values = list(key)
    if len(values) != len(items) or any(
        not isinstance(v, (Real, np.bool_)) or v not in (0, 1) for v in values
    ):
        raise ValueError("key needs exactly one 0 (reverse) or 1 (keep) per item")
    return np.asarray(values, dtype=int)


def profile_options(nsel, esub, sort, *, fraction=True):
    if isinstance(nsel, bool) or not isinstance(nsel, Integral) or nsel < 1:
        raise ValueError("nsel must be a positive integer")
    count = isinstance(esub, Integral) and not isinstance(esub, bool) and esub >= 0
    rate = fraction and isinstance(esub, Real) and 0 < esub < 1
    if not (count or rate):
        raise ValueError(
            "esub must be a nonnegative integer" + (" or a fraction in (0, 1)" if fraction else "")
        )
    if sort not in ("auto", "stable", "pascal"):
        raise ValueError("sort must be auto, stable or pascal")
