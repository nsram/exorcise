"""Keying, reliability and summaries from ITEMANAL."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .._validation import _as_float_matrix, _key_vector, bounds


def reverse_score(
    df: pd.DataFrame, key, scale: tuple[int, int], items: Sequence[str] | None = None
) -> pd.DataFrame:
    """Reflect items keyed 0 about the scale midpoint in a new DataFrame.

    A key value of 1 keeps the original response. Missing values remain missing.

    >>> raw = pd.DataFrame({"a": [1, 4], "b": [4, 1]})
    >>> reverse_score(raw, {"a": 1, "b": 0}, scale=(1, 4))["b"].tolist()
    [1.0, 4.0]
    """
    items = (
        list(items)
        if items is not None
        else (list(key.keys()) if isinstance(key, dict) else list(df.columns))
    )
    k = _key_vector(key, items)
    lo, hi = bounds(scale)
    out = df.copy()
    X = _as_float_matrix(df, items, scale=scale)
    X[:, k == 0] = lo + hi - X[:, k == 0]
    for j, it in enumerate(items):
        out[it] = X[:, j]
    return out


def cronbach_alpha(
    df: pd.DataFrame, items: Sequence[str] | None = None, version: str = "1997"
) -> dict:
    """Compute Cronbach's alpha with historical prorated respondent totals.

    Pass keyed items. The 1997 rule requires two answers per respondent and
    three respondents per item. The old rule requires three for both. Sparse
    rows and columns are removed until the selection is stable. Item and total
    population variances are used. Undefined results raise ValueError.
    """
    items = list(items) if items is not None else list(df.columns)
    X = _as_float_matrix(df, items)
    if version not in ("1997", "old"):
        raise ValueError("version must be 1997 or old")
    nsub_min = 2 if version == "1997" else 3
    # Removing sparse items may leave a formerly eligible row without answers.
    retained = np.arange(X.shape[1])
    while True:
        X = X[(~np.isnan(X)).sum(1) >= nsub_min]
        if len(X) < 3:
            raise ValueError("alpha requires at least three eligible respondents")
        good = (~np.isnan(X)).sum(0) >= 3
        if good.sum() < nsub_min:
            raise ValueError(f"alpha requires at least {nsub_min} eligible items")
        if good.all():
            break
        X, retained = X[:, good], retained[good]
    k = X.shape[1]
    n_ans = (~np.isnan(X)).sum(1)
    total = np.nansum(X, 1) * (k / n_ans)
    varia = np.nanvar(X, axis=0)
    vtot = total.var()
    if vtot == 0:
        raise ValueError("alpha is undefined for constant totals")
    a = (k / (k - 1)) * (1 - varia.sum() / vtot)
    if a > 1 + 1e-12:
        raise ValueError("Prorated alpha exceeds 1. Check missingness or use complete rows.")
    return {
        "alpha": float(a),
        "n_items": int(k),
        "n_subjects": int(X.shape[0]),
        "items_used": [items[j] for j in retained],
        "version": version,
    }


def respondent_totals(
    df: pd.DataFrame, items: Sequence[str] | None = None, select: Sequence[int] | None = None
) -> pd.DataFrame:
    """Summarize each respondent across selected keyed items.

    The selection uses 1-based positions and retains repetitions. Omit empty
    rows and columns. Totals prorate the mean to the retained item count.
    Variance uses the number of observed responses as its denominator.
    """
    items = list(items) if items is not None else list(df.columns)
    sel = list(select) if select is not None else list(range(1, len(items) + 1))
    if not sel or any(not isinstance(i, (int, np.integer)) or i < 1 or i > len(items) for i in sel):
        raise ValueError("select must contain 1-based item numbers")
    X = _as_float_matrix(df, [items[s - 1] for s in sel], allow_repeated=True)
    gs = (~np.isnan(X)).sum(1) > 0
    gi = (~np.isnan(X)).sum(0) > 0
    if not gs.any():
        raise ValueError("No observed answers in the selection")
    X = X[gs][:, gi]
    k = X.shape[1]
    n = (~np.isnan(X)).sum(1)
    total = np.nansum(X, 1) * (k / n)
    means = total / k
    vars_ = np.nansum((means[:, None] - X) ** 2, 1) / n
    gtot = total.mean()
    vtot = ((total - gtot) ** 2).mean()
    out = pd.DataFrame(
        {"subject_total": total, "subject_mean": means, "subject_variance": vars_},
        index=df.index[gs],
    )
    out.attrs = {
        "n_items": int(k),
        "n_subjects": int(len(out)),
        "selected_items": [int(s) for s, g in zip(sel, gi) if g],
        "grand_total_mean": float(gtot),
        "grand_subject_mean": float(gtot / k),
        "var_subject_total": float(vtot),
        "var_subject_mean": float(vtot / (k * k)),
    }
    return out


def item_totals(
    df: pd.DataFrame,
    items: Sequence[str] | None = None,
    subjects: Sequence | None = None,
    id_as_int: bool = True,
) -> pd.DataFrame:
    """Summarize each item across respondents using prorated totals.

    Keep each item's original 1-based position. Omit empty rows and columns.
    Numeric matching of subject IDs is the historical default. Set id_as_int
    to False to preserve distinctions such as "001" versus "1".
    """
    items = list(items) if items is not None else list(df.columns)
    d = df
    if subjects is not None:
        ids = (
            pd.to_numeric(
                pd.Series(df.index.astype(str).str.strip(), index=df.index), errors="coerce"
            )
            if id_as_int
            else pd.Series(df.index, index=df.index)
        )
        want = set(int(s) for s in subjects) if id_as_int else set(subjects)
        d = df[ids.isin(want).to_numpy()]
    X = _as_float_matrix(d, items)
    gs = (~np.isnan(X)).sum(1) > 0
    gi = (~np.isnan(X)).sum(0) > 0
    if not gs.any():
        raise ValueError("No observed answers in the selection")
    X = X[gs][:, gi]
    N = X.shape[0]
    n = (~np.isnan(X)).sum(0)
    total = np.nansum(X, 0) * (N / n)
    means = total / N
    vars_ = np.nansum((means[None, :] - X) ** 2, 0) / n
    gtot = total.mean()
    vtot = ((total - gtot) ** 2).mean()
    idx = [j + 1 for j in np.nonzero(gi)[0]]
    out = pd.DataFrame(
        {
            "item": [items[j - 1] for j in idx],
            "item_total": total,
            "item_mean": means,
            "item_variance": vars_,
        },
        index=pd.Index(idx, name="item_index"),
    )
    out.attrs = {
        "n_items": int(len(idx)),
        "n_subjects": int(N),
        "selected_subjects": [str(s) for s in (subjects if subjects is not None else d.index[gs])],
        "grand_item_total_mean": float(gtot),
        "grand_item_mean": float(gtot / N),
        "var_item_total": float(vtot),
        "var_item_mean": float(vtot / (N * N)),
    }
    return out
