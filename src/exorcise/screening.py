"""Respondent-level scores and separate decision rules."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from ._stats import _mahal_d2, chi2_ppf, chi2_sf_vec
from ._validation import _as_float_matrix, _key_vector, bounds, item_names
from ._version import __version__
from .detectors import _acquiescence, _antonym_pairs, _item_corr, _longstring, _psychant_scores
from .itemanal import rekey, sweed
from .pisa import clean_effort
from .registry import DEFAULT_FLAG_MODE, resolve_options
from .serialization import to_jsonable


def _pct_flags(scores: np.ndarray, threshold, percentile: float, direction: str):
    """With an absolute threshold
    the comparison is inclusive (>= or <=); with a percentile (linear
    interpolation over non-missing scores) it is exclusive (> or <).
    NaN scores are never flagged. Returns (flags, cutoff)."""
    s_ = np.asarray(scores, dtype=float)
    if threshold is not None:
        cut = float(threshold)
        with np.errstate(invalid="ignore"):
            f = s_ >= cut if direction == "high" else s_ <= cut
        return f & ~np.isnan(s_), cut
    obs = s_[~np.isnan(s_)]
    if not obs.size:
        return np.zeros(len(s_), dtype=bool), None
    cut = float(np.percentile(obs, percentile))
    with np.errstate(invalid="ignore"):
        f = s_ > cut if direction == "high" else s_ < cut
    return f & ~np.isnan(s_), cut


def screen(
    df: pd.DataFrame,
    items: Sequence[str],
    key=None,
    scale: tuple[int, int] = (1, 4),
    methods: str | Iterable[str] = "all",
    group: str | None = None,
    flag_mode: str = DEFAULT_FLAG_MODE,
    flag_full_grid_identical: bool = False,
    **cutoffs,
) -> pd.DataFrame:
    """Score raw answers in questionnaire order, with one flag per method.

    A key uses 1 to keep a score and 0 to reverse it. Only respondent profiles
    and Mahalanobis distances use the optional group column. The default "ier"
    mode uses strict percentiles for pattern measures. "fixed" uses fixed rules.
    Inspect methods() for available options and describe(name) for a single method.

    The returned DataFrame retains the original row index. Attributes record
    the key, resolved options, cutoffs, selected pairs and skipped calculations.
    Unavailable scores have false flags for compatibility. Use summarize()
    to distinguish unavailable scores from evaluated records.
    """
    items = item_names(items)
    k = len(items)
    ms, c = resolve_options(methods, flag_mode, cutoffs, k)
    if not isinstance(flag_full_grid_identical, bool):
        raise ValueError("flag_full_grid_identical must be a boolean")
    if group is not None and (group not in df.columns or df[group].isna().any()):
        raise ValueError("group must name a column without missing values")
    if scale is None:
        if {"sweed", "acquiescence", "extreme"} & set(ms):
            raise ValueError(
                "Provide scale for respondent profiles, acquiescence or extreme scores"
            )
    else:
        lo, hi = bounds(scale)
    X = _as_float_matrix(df, items, scale=scale)
    kv = _key_vector(key, items) if key is not None else None
    nans = np.isfinite(X).sum(1)
    few = nans < c["min_answered"]
    out = pd.DataFrame({"n_answered": nans}, index=df.index)
    attrs = dict(
        items=items,
        key=kv,
        scale=scale,
        methods=ms,
        group=group,
        flag_mode=flag_mode,
        flag_full_grid_identical=flag_full_grid_identical,
        version=__version__,
        params=c,
        cutoffs_used={},
        skipped={},
    )
    cu = attrs["cutoffs_used"]

    def decide(name, scores, direction):
        eligible = np.where(few, np.nan, scores)
        # The historical percentile for a run includes zero-length runs.
        if name == "longstring" and flag_mode == "ier" and "min_answered" not in cutoffs:
            eligible = scores
        f, cu[name] = _pct_flags(
            eligible, c[name + "_threshold"], c[name + "_percentile"], direction
        )
        return f

    if "longstring" in ms:
        length = _longstring(X, c["longstring_na_rm"])
        out["longstring"] = length
        out["longstring_flag"] = decide("longstring", length, "high")
    if "irv" in ms:
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.nansum(X, 1) / nans
            sd = np.sqrt(np.nansum((X - mu[:, None]) ** 2, 1) / nans)
        out["irv"] = sd
        out["irv_flag"] = decide("irv", sd, "low")
    if "psychant" in ms:
        corr = _item_corr(X, c["item_correlations"])
        pairs, pr, rule = _antonym_pairs(
            corr,
            c["psychant_critval"],
            c["psychant_fallback"],
            c["psychant_min_pairs"],
            c["psychant_max_pairs"],
        )
        r, diag = _psychant_scores(X, pairs, c["item_correlations"] == "pairwise")
        out["psychant"], out["psychant_npairs"] = r, diag
        out["psychant_flag"] = decide("psychant", r, "high")
        attrs["psychant_pairs"] = [
            [items[i], items[j], round(float(v), 4)] for (i, j), v in zip(pairs, pr)
        ]
        attrs["psychant_rule"] = rule
        if len(pairs) < 2:
            attrs["skipped"]["psychant"] = "fewer than two qualifying pairs"
    if "acquiescence" in ms:
        acq, both, selected = _acquiescence(
            X, items, kv, scale, c["agree"], c["acquiescence_pairs"]
        )
        out["acquiescence"], out["acq_both_share"] = acq, both
        attrs["acquiescence_pairs"] = selected or "all items"
        if c["acquiescence_rule"] == "agree_both_all":
            out["acquiescence_flag"] = (~few) & (both >= 1)
            cu["acquiescence"] = 1.0
            if not selected:
                attrs["skipped"]["acquiescence"] = "requires both key directions or explicit pairs"
        else:
            out["acquiescence_flag"] = decide("acquiescence", acq, "high")
    if "extreme" in ms:
        with np.errstate(invalid="ignore", divide="ignore"):
            ext = ((X == lo) | (X == hi)).sum(1) / nans
            out["extreme_share"] = ext
            out["midpoint_share"] = (X == (lo + hi) / 2).sum(1) / nans
        out["extreme_avoid_flag"] = decide("extreme", ext, "low")
    if "effort" in ms:
        _effort(df, out, c, attrs)
    if {"mahalanobis", "sweed"}.intersection(ms):
        groups = (
            {None: np.arange(len(df))}
            if group is None
            else df.groupby(group, sort=False, observed=True).indices
        )
        if "mahalanobis" in ms:
            _distance(X, out, c["confidence"], groups, attrs)
        if "sweed" in ms:
            _profiles(df, out, items, kv, scale, groups, c, attrs)
    if flag_full_grid_identical and flag_mode == "ier":
        identical = (nans == k) & (X == X[:, [0]]).all(1)
        attrs["full_grid_identical_added"] = int(identical.sum())
        for col in ("longstring_flag", "irv_flag"):
            if col in out:
                out[col] = out[col].to_numpy(bool) | identical
    out.attrs = to_jsonable(attrs)
    return out


def _effort(df, out, c, attrs):
    real, hyp = c["effort_cols"]
    for name, col in [("effort_real", real), ("effort_hyp", hyp)]:
        out[name] = clean_effort(df[col]) if col in df else np.nan
    out["effort_gap"] = out.effort_hyp - out.effort_real
    out["effort_low_flag"] = out.effort_real.le(c["effort_low_max"])
    if real in df:
        attrs["cutoffs_used"]["effort"] = {"low_if_effort_real_at_most": c["effort_low_max"]}
    else:
        attrs["skipped"]["effort"] = f"missing {real}"
        attrs["effort"] = f"skipped: missing {real}"


def _distance(x, out, confidence, groups, attrs):
    k = x.shape[1]
    crit = chi2_ppf(confidence, k)
    d2 = np.full(len(x), np.nan)
    details = []
    for group, idx in groups.items():
        d2[idx] = _mahal_d2(x[idx])
        n = int(np.isfinite(x[idx]).all(axis=1).sum())
        details.append(
            dict(
                group=group,
                complete=n,
                scored=int(np.isfinite(d2[idx]).sum()),
                reachable=bool(n >= max(k, 2) and (n - 1) ** 2 / n > crit),
            )
        )
    out["mahal_d"] = np.sqrt(d2)
    out["mahal_d2"] = d2
    out["mahal_p"] = chi2_sf_vec(d2, k)
    out["mahal_flag"] = out.mahal_d > math.sqrt(crit)
    attrs["cutoffs_used"]["mahalanobis_d"] = round(math.sqrt(crit), 6)
    attrs["mahalanobis_groups"] = details


def _profiles(df, out, items, key, scale, groups, c, attrs):
    scores = np.full(len(df), np.nan)
    ranks = np.full(len(df), np.nan)
    flags = np.zeros(len(df), dtype=bool)
    details = []
    if key is None:
        attrs["sweed"] = "skipped: needs key"
        attrs["skipped"]["sweed"] = "needs key"
    else:
        keyed = rekey(df.loc[:, items], key, scale, items)
        for label, idx in groups.items():
            sub = keyed.iloc[idx]
            n = int((sub.notna().sum(axis=1) >= 2).sum())
            record = dict(group=label, eligible=n, flagged=0)
            details.append(record)
            if n < c["sweed_nsel"] * 2:
                record["reason"] = "too few eligible respondents"
                continue
            budget = c["sweed_esub"]
            if budget >= n:
                record["reason"] = "review count would select every eligible respondent"
                budget = 0
            result = sweed(
                sub, items, key, scale, nsel=c["sweed_nsel"], esub=budget, sort=c["sweed_sort"]
            )
            scores[idx] = result.sweed_index
            ranks[idx] = result.sweed_rank
            flags[idx] = result.sweed_weeded
            record["flagged"] = int(flags[idx].sum())
    attrs["sweed_groups"] = details
    out["sweed_index"], out["sweed_rank"], out["sweed_flag"] = scores, ranks, flags
