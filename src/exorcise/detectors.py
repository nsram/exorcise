"""Array-based response pattern and pair statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _item_corr(X: np.ndarray, mode: str) -> np.ndarray:
    if mode == "pairwise":
        return pd.DataFrame(X).corr().to_numpy()
    # "complete": np.corrcoef semantics - an item with ANY missing value
    # gets NaN correlations, so it can never enter a pair.
    if X.shape[0] < 2 or X.shape[1] < 2:
        return np.full((X.shape[1], X.shape[1]), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(X, rowvar=False)


def _antonym_pairs(C: np.ndarray, critval: float, fallback: bool, min_pairs: int, max_pairs: int):
    """Antonym pair rule: lower-triangle pairs (i > j) with r <= critval.
    Optional fallback=True: if fewer than min_pairs qualify, take the
    most negative pairs (cap max_pairs), Goldberg's top-30 rule as reported by
    Meade & Craig (2012)."""
    ri, ci = np.tril_indices(C.shape[0], k=-1)
    r = C[ri, ci]
    sel = (r <= critval) & np.isfinite(r)
    rule = f"r <= {critval} (correlation rule)"
    if fallback and sel.sum() < min_pairs:
        neg = np.nonzero((r < 0) & np.isfinite(r))[0]
        neg = neg[np.argsort(r[neg], kind="stable")][:max_pairs]
        sel = np.zeros(len(r), bool)
        sel[neg] = True
        rule = (
            f"Fixed-rule fallback: fewer than {min_pairs} pairs had r <= {critval}; "
            f"used the {int(sel.sum())} most negative pairs (cap {max_pairs})"
        )
    return np.stack((ri[sel], ci[sel]), axis=1), r[sel], rule


def _psychant_scores(X: np.ndarray, pairs: np.ndarray, pairwise: bool):
    """within-person r between left and right items
    of the pairs; zero variance -> 0.0; complete mode needs every selected item
    answered; pairwise mode needs >= 2 answered pairs; < 2 pairs -> NaN."""
    n = len(X)
    if len(pairs) < 2:
        return np.full(n, np.nan), np.zeros(n, int)
    A, B = X[:, pairs[:, 0]], X[:, pairs[:, 1]]
    m = ~np.isnan(A) & ~np.isnan(B)
    allf = (~np.isnan(X[:, np.unique(pairs)])).all(1)
    if not pairwise:
        m = np.repeat(allf[:, None], len(pairs), 1)
    cnt = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = np.where(m, A, 0).sum(1) / cnt
        mb = np.where(m, B, 0).sum(1) / cnt
        da = np.where(m, A - ma[:, None], 0.0)
        db = np.where(m, B - mb[:, None], 0.0)
        saa, sbb = (da * da).sum(1), (db * db).sum(1)
        r = (da * db).sum(1) / np.sqrt(saa * sbb)
    r = np.where((saa == 0) | (sbb == 0), 0.0, r)
    r = np.clip(r, -1.0, 1.0)
    bad = (cnt < 2) if pairwise else ~allf
    r[bad] = np.nan
    diag = cnt if pairwise else allf * len(pairs)
    return r, diag


def _longstring(X: np.ndarray, na_rm: bool = True) -> np.ndarray:
    """Scan in display order, using one vector of each state per respondent."""
    run = np.zeros(len(X))
    best = np.zeros(len(X))
    last = np.full(len(X), np.nan)
    for column in X.T:
        missing = np.isnan(column)
        step = np.where(column == last, run + 1, 1)
        run = np.where(missing, run if na_rm else 0, step)
        last = np.where(missing, last if na_rm else np.nan, column)
        np.maximum(best, run, out=best)
    return best


def _acquiescence(X, items, key, scale, agree, pairs):
    """Return endorsement, joint agreement and the actual pairs used."""
    lo, hi = scale
    oriented = X if agree == "high" else lo + hi - X
    both = np.full(len(X), np.nan)
    explicit = pairs is not None
    if explicit:
        lookup = {name: i for i, name in enumerate(items)}
        if not isinstance(pairs, (list, tuple)) or not pairs:
            raise ValueError("acquiescence_pairs must contain item pairs")
        for pair in pairs:
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or pair[0] == pair[1]
                or any(it not in lookup for it in pair)
            ):
                raise ValueError(f"Invalid acquiescence pair {pair!r}")
        pos, neg = zip(*[(lookup[a], lookup[b]) for a, b in pairs])
    elif key is not None:
        pos = np.flatnonzero(key == 1).tolist()
        neg = np.flatnonzero(key == 0).tolist()
        n = min(len(pos), len(neg))
        pos, neg = pos[:n], neg[:n]
    else:
        pos, neg = [], []
    mid = (lo + hi) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        if pos:
            left, right = oriented[:, pos], oriented[:, neg]
            means = (left + right) / 2
            count = np.isfinite(means).sum(1)
            raw = np.nansum(means, 1) / count
            if explicit:
                both = ((left > mid) & (right > mid)).sum(1) / count
            else:
                # The historical fixed rule uses all observed cross-key combinations.
                agree = oriented > mid
                observed = ~np.isnan(oriented)
                both = (agree[:, key == 1].sum(1) * agree[:, key == 0].sum(1)) / (
                    observed[:, key == 1].sum(1) * observed[:, key == 0].sum(1)
                )
        else:
            raw = np.nansum(oriented, 1) / np.isfinite(oriented).sum(1)
    return (
        np.clip((raw - lo) / (hi - lo), 0.0, 1.0),
        both,
        [[items[p], items[q]] for p, q in zip(pos, neg)],
    )
