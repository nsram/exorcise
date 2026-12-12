"""Item-level analysis with explicit missing-data conventions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._validation import _as_float_matrix, item_names, profile_options
from .grid import Grid
from .itemanal import (
    cronbach_alpha,
    information_beta,
    item_profiles,
    item_totals,
    respondent_totals,
    reverse_score,
)
from .serialization import to_jsonable


def items_report(
    df: pd.DataFrame,
    items: Sequence[str],
    key=None,
    scale: tuple[int, int] | None = None,
    iweed_nsel: int = 1,
    iweed_esub: int = 0,
    subjects: Sequence | None = None,
    alpha_version: str = "1997",
    *,
    include_beta: bool = False,
    return_information: bool = True,
) -> dict:
    """Build a JSON-ready historical report from raw answers.

    Provide bounds with a scoring key. The optional subject IDs filter every
    section (alpha, beta, item totals, item profiles, respondent totals).
    Experimental BETA is left out unless include_beta=True; most of its value on
    typical data is estimation bias, so compare it with a shuffled baseline.
    return_information=False omits its matrix. Sparse inputs keep valid sections.
    """
    items = item_names(items)
    if key is not None and scale is None:
        raise ValueError("Provide scale when using a key")
    if not isinstance(include_beta, bool) or not isinstance(return_information, bool):
        raise ValueError("include_beta and return_information must be booleans")
    if alpha_version not in ("1997", "old"):
        raise ValueError("alpha_version must be 1997 or old")
    profile_options(iweed_nsel, iweed_esub, "pascal", fraction=False)
    if subjects is not None:
        ids = list(subjects)
        # NFA IDs are zero-padded strings but historical .SET files use numbers.
        if all(isinstance(s, (int, np.integer)) for s in ids):
            labels = pd.to_numeric(df.index, errors="coerce")
        else:
            labels = df.index
        if not labels.is_unique or not set(ids).issubset(labels):
            raise ValueError("subjects must match unambiguous respondent IDs")
        df = df.loc[labels.isin(ids)]
    _as_float_matrix(df, items, scale=scale)
    d = reverse_score(df, key, scale, items) if key is not None else df
    report = dict(n_rows=len(d), items=items, rekeyed=key is not None)
    try:
        report["alpha"] = cronbach_alpha(d, items, version=alpha_version)
    except ValueError as error:
        report["alpha"] = {"error": str(error)}
    if include_beta:
        try:
            report["beta_experimental"] = information_beta(
                d, items, return_information=return_information
            )
        except ValueError as error:
            report["beta_experimental"] = {"error": str(error), "experimental": True}
    for section, fn, options in [
        ("itotal", item_totals, {}),
        ("iweed", item_profiles, dict(nsel=iweed_nsel, esub=iweed_esub, sort="auto")),
        ("stotal_summary", respondent_totals, {}),
    ]:
        try:
            table = fn(d, items, **options)
            report[section] = (
                table.attrs
                if section == "stotal_summary"
                else dict(summary=table.attrs, rows=table.reset_index().to_dict(orient="records"))
            )
        except ValueError as error:
            report[section] = {"error": str(error)}
    return to_jsonable(report)


@dataclass
class ItemAnalysis:
    """Complete-case reliability and a table with one row per item."""

    items: pd.DataFrame
    alpha: float
    n_complete: int
    beta: dict | None = None


def _alpha_from_variances(variances, total_variance):
    k = len(variances)
    if k < 2 or total_variance <= 0:
        return float("nan")
    return float(k / (k - 1) * (1 - sum(variances) / total_variance))


def analyze_items(df: pd.DataFrame, *, grid: Grid, include_beta: bool = False) -> ItemAnalysis:
    """Analyze raw responses. All correlations and alphas use the same complete cases.

    Counts, means and missing fractions use each item's observed answers.
    The item-rest correlation excludes the item from its comparison total.
    Undefined statistics are NaN. BETA is optional and omits the information matrix.
    """
    d = reverse_score(df, grid.key, grid.scale, grid.items).loc[:, list(grid.items)]
    complete = d.dropna().to_numpy(float)
    n, k = complete.shape
    result = pd.DataFrame(dict(n=d.count(), missing_fraction=d.isna().mean(), mean=d.mean()))
    rest = np.full(k, np.nan)
    deleted = np.full(k, np.nan)
    alpha = float("nan")
    if n >= 2:
        totals = complete.sum(1)
        variances = complete.var(0)
        alpha = _alpha_from_variances(variances, totals.var())
        for j in range(k):
            without = totals - complete[:, j]
            var = without.var()
            if variances[j] > 0 and var > 0:
                rest[j] = np.corrcoef(complete[:, j], without)[0, 1]
            deleted[j] = _alpha_from_variances(np.delete(variances, j), var)
    result["item_rest_r"] = rest
    result["alpha_if_deleted"] = deleted
    beta = information_beta(d, return_information=False) if include_beta else None
    return ItemAnalysis(result, alpha, n, beta)
