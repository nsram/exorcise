"""Convenience API for exploratory assessment and interpretable summaries."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd

from .grid import Grid
from .registry import methods as _methods
from .screening import screen
from .serialization import to_jsonable

_COLUMNS = {m["name"]: (m["columns"][0], m["columns"][-1]) for m in _methods("screen")}


def _score_and_flag(method, settings):
    score, flag = _COLUMNS[method]
    if method == "acquiescence" and settings["params"]["acquiescence_rule"] == "agree_both_all":
        score = "acq_both_share"
    return score, flag


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Show score coverage and flag counts, with the actual score used by each rule.

    Counts are over the whole input. Individual group diagnostics are in attrs.
    A score may be present even if a flag rule requires more observed answers.
    """
    attrs = rows.attrs
    if "methods" not in attrs:
        raise ValueError("Pass the original result of screen(), screen_pisa() or assess().rows")
    records = []
    for name in attrs["methods"]:
        score, flag = _score_and_flag(name, attrs)
        count = rows[score].count()
        flagged = int(rows[flag].sum()) if flag in rows and rows[flag].notna().any() else None
        records.append(
            dict(
                method=name,
                score=score,
                scored=count,
                unscored=len(rows) - count,
                flagged=flagged,
                reason=attrs["skipped"].get(name, ""),
            )
        )
    result = pd.DataFrame(records).set_index("method")
    result["flagged"] = result["flagged"].astype("Int64")
    return result


@dataclass
class Assessment:
    """Scores with optional decisions. The DataFrame retains respondent IDs."""

    rows: pd.DataFrame

    @property
    def settings(self) -> dict:
        return self.rows.attrs

    def summary(self) -> pd.DataFrame:
        """Count available scores and positive decisions by method."""
        return summarize(self.rows)

    def explain(self, respondent_id) -> dict:
        """Show one record with score, decision rule and available evidence."""
        row = self.rows.loc[respondent_id]
        attrs = self.settings
        result = {}
        for name in attrs["methods"]:
            score, flag = _score_and_flag(name, attrs)
            label = "mahalanobis_d" if name == "mahalanobis" else name
            details = dict(
                score=score,
                value=row[score],
                flag=row.get(flag),
                cutoff=attrs["cutoffs_used"].get(label),
            )
            if name == "sweed":
                details.update(rank=row["sweed_rank"], budget=attrs["params"]["sweed_esub"])
            if name == "psychant":
                details["pairs"] = attrs["psychant_pairs"]
            if name in attrs["skipped"]:
                details["reason"] = attrs["skipped"][name]
            result[name] = details
        return to_jsonable(
            dict(
                id=respondent_id,
                n_answered=row["n_answered"],
                flag_mode=attrs["flag_mode"],
                methods=result,
            )
        )


def assess(
    df: pd.DataFrame,
    items: Sequence[str] | None = None,
    *,
    grid: Grid | None = None,
    methods: str | Iterable[str] = ("longstring", "irv"),
    flag_mode: str | None = None,
    group: str | None = None,
    **options,
) -> Assessment:
    """Score raw responses without automatic flags unless a flag_mode is chosen.

    Supply either item names or a Grid. Use a Grid for scale-based methods.
    With no flag mode the returned table contains descriptive scores only.
    """
    if (items is None) == (grid is None):
        raise ValueError("Specify exactly one of items or grid")
    if not df.index.is_unique or df.index.hasnans:
        raise ValueError("assess requires unique respondent IDs without missing values")
    if flag_mode is None:
        decisions = {
            name
            for name in options
            if name.endswith(("_threshold", "_percentile"))
            or name
            in (
                "sweed_esub",
                "confidence",
                "flag_full_grid_identical",
                "effort_low_max",
                "acquiescence_rule",
                "min_answered",
            )
        }
        if decisions:
            raise ValueError(f"Specify flag_mode for decision options {sorted(decisions)}")
    if grid is not None:
        if {"key", "scale", "agree"} & options.keys():
            raise ValueError("Specify key, scale and agreement direction in the grid only")
        items = grid.items
        options.update(key=grid.key, scale=grid.scale, agree=grid.agree)
    else:
        options.setdefault("scale", None)
    if flag_mode is None:
        options["sweed_esub"] = 0
    names = methods if isinstance(methods, str) else list(methods)
    result = screen(
        df,
        items,
        methods=names,
        group=group,
        flag_mode="ier" if flag_mode is None else flag_mode,
        **options,
    )
    if "sweed" in result.attrs["methods"] and result.attrs["key"] is None:
        raise ValueError("Respondent profiles require a scoring key. Supply a Grid.")
    result["missing_fraction"] = 1 - result.n_answered / len(result.attrs["items"])
    raw = df.loc[:, result.attrs["items"]].apply(pd.to_numeric)
    result["full_grid_identical"] = raw.notna().all(axis=1) & raw.eq(raw.iloc[:, 0], axis=0).all(
        axis=1
    )
    if flag_mode is None:
        result = result.drop(columns=[c for c in result if c.endswith("_flag")])
        result.attrs["flag_mode"] = None
        result.attrs["cutoffs_used"] = {}
        if "irv" in result:
            result.loc[result.n_answered < 2, "irv"] = float("nan")
        if "longstring" in result:
            result.loc[result.n_answered == 0, "longstring"] = float("nan")
    else:
        for name in result.attrs["methods"]:
            score, flag = _score_and_flag(name, result.attrs)
            missing = result[score].isna()
            if name in {"longstring", "irv", "psychant", "extreme", "acquiescence"}:
                missing |= result.n_answered < result.attrs["params"]["min_answered"]
            if name == "sweed":
                for detail in result.attrs.get("sweed_groups", []):
                    if "reason" in detail:
                        missing |= True if group is None else df[group].eq(detail["group"])
            result[flag] = result[flag].astype("boolean").mask(missing)
    return Assessment(result)
