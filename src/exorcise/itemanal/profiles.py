"""sweed and iweed with historical sorting and profile conventions."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .._validation import _as_float_matrix, _key_vector, bounds, profile_options


def _exchange_sort(carr: np.ndarray, ind: np.ndarray):
    """Exact replica of Sriram's 'quicksort' procedure in SWEED.PAS / IWEED.PAS.

    Despite its name it is an exchange sort: for i, for j>i, swap if
    carr[j] < carr[i] (strict). Ties keep a specific, non-stable order; this
    replica reproduces it so weeded rows match the originals. Vectorised per pass.
    """
    carr = np.asarray(carr, dtype=float).copy()
    ind = np.asarray(ind).copy()
    n = len(carr)
    for i in range(n - 1):
        seg = carr[i + 1 :]
        pm = np.minimum.accumulate(np.concatenate(([carr[i]], seg)))[:-1]
        rec = np.nonzero(seg < pm)[0]
        if rec.size == 0:
            continue
        pos = rec + i + 1
        vals = carr[pos].copy()
        ids = ind[pos].copy()
        carr[pos] = np.concatenate(([carr[i]], vals[:-1]))
        ind[pos] = np.concatenate(([ind[i]], ids[:-1]))
        carr[i] = vals[-1]
        ind[i] = ids[-1]
    return carr, ind


def _sort(carr: np.ndarray, sort: str):
    ind = np.arange(len(carr))
    if sort == "pascal" or (sort == "auto" and len(carr) <= 5000):
        return _exchange_sort(carr, ind)
    o = np.argsort(carr, kind="stable")
    return carr[o], ind[o]


def _pearson_rows(X: np.ndarray, p: np.ndarray):
    """Sriram's 'compute' Pearson formula, row-wise, over cells where both the
    row of X and profile p are non-missing. Returns (r, den_nonzero)."""
    m = ~np.isnan(X) & ~np.isnan(p)[None, :]
    Xz = np.where(m, X, 0.0)
    P = np.where(m, np.nan_to_num(p)[None, :], 0.0)
    n = m.sum(1).astype(float)
    sx, sy = P.sum(1), Xz.sum(1)
    sx2, sy2, sxy = (P * P).sum(1), (Xz * Xz).sum(1), (P * Xz).sum(1)
    num = n * sxy - sx * sy
    a = np.maximum(n * sx2 - sx * sx, 0.0)
    b = np.maximum(n * sy2 - sy * sy, 0.0)
    den = np.sqrt(a) * np.sqrt(b)
    ok = den != 0
    r = np.zeros(len(n))
    r[ok] = num[ok] / den[ok]
    return r, ok


def respondent_profiles(
    df: pd.DataFrame,
    items: Sequence[str],
    key,
    scale: tuple[int, int],
    nsel: int = 2,
    esub: int | float = 5,
    sort: str = "auto",
) -> pd.DataFrame:
    """Compare each respondent with raw profiles formed from keyed means.

    Pass already keyed data, the original scoring key and the scale bounds.
    Respondents need at least two answers. Sort their keyed means in ascending
    order, split into nsel groups and add any remainder to the last group.
    Average the absolute correlations with the raw group profiles. A zero
    denominator contributes zero. The smallest scores receive review priority.

    esub is a count or a fraction in (0, 1) rounded up per eligible group.
    sort="auto" uses Pascal exchange sort through 5,000 rows, then stable sort.
    Both can split ties by input order. For replication, ranks include excluded
    rows first. Use sweed_excluded to separate these from scored rows.
    """
    items = list(items)
    profile_options(nsel, esub, sort)
    k = _key_vector(key, items)
    lo, hi = bounds(scale)
    X = _as_float_matrix(df, items, scale=scale)
    nsub, nitem = X.shape
    nans = (~np.isnan(X)).sum(1)
    bad_s = nans < 2
    bad_i = (~np.isnan(X)).sum(0) < 2
    nbads = int(bad_s.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        carr = np.where(bad_s, -np.inf, np.nansum(X, 1) / np.maximum(nans, 1))
    _, ind = _sort(carr, sort)
    R = X.copy()
    R[:, k == 0] = lo + hi - R[:, k == 0]  # un-rekey -> raw
    lsub = nsub - nbads
    if lsub < nsel or esub > lsub:
        raise ValueError("sweed profiles or review count exceed eligible respondents")
    times, left = divmod(lsub, nsel)
    order = ind[nbads:]
    vectors = np.full((nsel, nitem), np.nan)
    for g in range(nsel):
        members = list(order[g * times : (g + 1) * times])
        if g == nsel - 1 and left > 0:
            members += list(order[nsel * times : nsel * times + left])
        M = R[members]
        with np.errstate(invalid="ignore", divide="ignore"):
            prof = np.nansum(M, 0) / (~np.isnan(M)).sum(0)
        prof[bad_i] = np.nan
        prof[(~np.isnan(M)).sum(0) == 0] = np.nan
        vectors[g] = prof
    pm = np.zeros(nsub)
    for g in range(nsel):
        r, _ = _pearson_rows(R, vectors[g])
        pm += np.abs(r)
    idx = pm / nsel
    carr2 = np.where(bad_s, -np.inf, idx)
    _, ind2 = _sort(carr2, sort)
    e = int(math.ceil(esub * lsub)) if 0 < esub < 1 else int(esub)
    weeded = np.zeros(nsub, dtype=bool)
    weeded[ind2[nbads : nbads + e]] = True
    rank = np.empty(nsub, dtype=int)
    rank[ind2] = np.arange(1, nsub + 1)
    out = pd.DataFrame(
        {
            "sweed_index": np.where(bad_s, np.nan, idx),
            "sweed_rank": rank,
            "sweed_weeded": weeded,
            "sweed_excluded": bad_s,
        },
        index=df.index,
    )
    out.attrs = {
        "method": "sweed",
        "nsel": nsel,
        "esub": e,
        "n_subjects": int(lsub),
        "n_items": int(nitem - bad_i.sum()),
        "sort": sort,
        "index_order_worst_to_best": [str(df.index[i]) for i in ind2],
    }
    return out


def mask_respondents(df: pd.DataFrame, items: Sequence[str], result: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with selected and excluded respondents' items set to missing.

    The result of respondent_profiles is aligned by unique respondent ID.
    """
    if (
        not df.index.is_unique
        or not result.index.is_unique
        or df.index.hasnans
        or result.index.hasnans
        or len(df) != len(result)
        or not df.index.isin(result.index).all()
    ):
        raise ValueError("sweed output requires identical, unique, nonmissing respondent IDs")
    flags = result.loc[df.index, ["sweed_weeded", "sweed_excluded"]]
    if flags.isna().any().any() or not all(pd.api.types.is_bool_dtype(t) for t in flags.dtypes):
        raise ValueError("Expected two complete boolean sweed masks")
    out = df.copy()
    drop = flags.any(axis=1).to_numpy()
    out.loc[drop, list(items)] = np.nan
    return out


def item_profiles(
    df: pd.DataFrame, items: Sequence[str], nsel: int = 1, esub: int = 2, sort: str = "pascal"
) -> pd.DataFrame:
    """Compare each keyed item with groups of items ranked by their mean.

    Respondents and items need at least three observed responses each.
    The index is a mean signed correlation with group response means. An
    item contributes to its own group. For corrected item-rest correlations
    use analyze_items. esub selects the lowest scoring eligible items.
    """
    items = list(items)
    X = _as_float_matrix(df, items)
    nsub, nitem = X.shape
    profile_options(nsel, esub, sort, fraction=False)
    bad_s = (~np.isnan(X)).sum(1) <= 2
    bad_i = (~np.isnan(X)).sum(0) <= 2
    nbadi = int(bad_i.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        carr = np.where(bad_i, -np.inf, np.nansum(X, 0) / (~np.isnan(X)).sum(0))
    _, ind = _sort(carr, sort)
    lite = nitem - nbadi
    if lite < nsel or esub > lite or bad_s.all():
        raise ValueError("Too few eligible items or respondents for iweed")
    times, left = divmod(lite, nsel)
    order = ind[nbadi:]
    vecs = np.full((nsel, nsub), np.nan)
    for g in range(nsel):
        members = list(order[g * times : (g + 1) * times])
        if g == nsel - 1 and left > 0:
            members += list(order[nsel * times : nsel * times + left])
        M = X[:, members]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.nansum(M, 1) / (~np.isnan(M)).sum(1)
        v[bad_s] = np.nan
        vecs[g] = v
    pm = np.zeros(nitem)
    for g in range(nsel):
        r, _ = _pearson_rows(X.T, vecs[g])
        pm += r
    idx = pm / nsel
    carr2 = np.where(bad_i, -np.inf, idx)
    _, ind2 = _sort(carr2, sort)
    weeded = np.zeros(nitem, dtype=bool)
    weeded[ind2[nbadi : nbadi + esub]] = True
    rank = np.empty(nitem, dtype=int)
    rank[ind2] = np.arange(1, nitem + 1)
    out = pd.DataFrame(
        {
            "item_index": np.arange(1, nitem + 1),
            "iweed_index": np.where(bad_i, np.nan, idx),
            "iweed_rank": rank,
            "iweed_weeded": weeded,
            "iweed_excluded": bad_i,
        },
        index=pd.Index(items, name="item"),
    )
    out.attrs = {
        "method": "iweed",
        "nsel": nsel,
        "esub": esub,
        "n_subjects": int(nsub - bad_s.sum()),
        "n_items": int(lite),
    }
    return out
