"""PISA grid definitions, data cleaning and screening presets."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .registry import DEFAULT_FLAG_MODE

# Path pattern of a PISA student extract (one row per student, v9 column names). Set it, or pass path=.
PISA_EXTRACT = os.environ.get("EXORCISE_PISA_EXTRACT", "v9_stu_{cycle}.parquet")
# Optional derived 2012 file with ST87Q01-Q09 (row-aligned with the 2012 extract). Set it, or pass st87_path=.
PISA_2012_ST87 = os.environ.get("EXORCISE_PISA2012_ST87", "")
BELONGING = ["outsider", "friends", "belong", "awkward", "liked", "lonely"]
BELONGING_2012_EXTRA = ["happy", "ideal", "satisfied"]  # ST87Q07, Q08, Q09 (2012 only)
BELONGING9 = BELONGING + BELONGING_2012_EXTRA  # the full 2012 paper grid, questionnaire order
DISCIPLINE = ["dis_listen", "dis_noise", "dis_wait", "dis_work", "dis_start"]
PISA_CODES = {
    2012: {
        "belonging": dict(zip(BELONGING, [f"ST87Q0{i}" for i in range(1, 7)])),
        "belonging_extra_2012_only": dict(
            zip(BELONGING_2012_EXTRA, ["ST87Q07", "ST87Q08", "ST87Q09"])
        ),
        "discipline": dict(zip(DISCIPLINE, [f"ST81Q0{i}" for i in range(1, 6)])),
        "effort": {
            "EFFORT1": "CLCUSE301",
            "EFFORT2": "CLCUSE302",
            "DEFFORT": "DEFFORT (= EFFORT2 - EFFORT1)",
        },
    },
    2015: {
        "belonging": dict(zip(BELONGING, [f"ST034Q0{i}TA" for i in range(1, 7)])),
        "discipline": dict(zip(DISCIPLINE, [f"ST097Q0{i}TA" for i in range(1, 6)])),
        "effort": None,
    },
    2018: {
        "belonging": dict(zip(BELONGING, [f"ST034Q0{i}TA" for i in range(1, 7)])),
        "discipline": dict(zip(DISCIPLINE, [f"ST097Q0{i}TA" for i in range(1, 6)])),
        "effort": {"EFFORT1": "EFFORT1", "EFFORT2": "EFFORT2"},
    },
}
# Key so that REKEYED high = more belonging (PISA coding is 1 strongly agree .. 4 strongly disagree):
# negative-worded items (outsider, awkward, lonely) are 1 = keep; positive-worded are 0 = reverse.
# ST87Q07-Q09 (happy, ideal, satisfied) are positively worded ("I feel happy at school", "Things are ideal in
# my school", "I am satisfied with my school"), so they are 0 = reverse, like friends / belong / liked.
# The PISA 2012 codebook gives no item direction; the direction comes from the wording on the paper form.
BELONGING_KEY = {"outsider": 1, "friends": 0, "belong": 0, "awkward": 1, "liked": 0, "lonely": 1}
BELONGING9_KEY = {**BELONGING_KEY, "happy": 0, "ideal": 0, "satisfied": 0}
PISA_MISSING = {
    2012: {7: "N/A (not administered)", 8: "Invalid", 9: "Missing"},
    2015: {5: "Valid Skip", 6: "Not Reached", 7: "Not Applicable", 8: "Invalid", 9: "No Response"},
    2018: {5: "Valid Skip", 7: "Not Applicable", 8: "Invalid", 9: "No Response"},
}
# PISA preset: agree="low" (1 = strongly agree), respondent profiles with two groups and
# esub = 1% of the eligible students per country ("sweed_esub = 1% per country"), groups = country.
PISA_DEFAULTS = {"agree": "low", "group": "CNT", "sweed_nsel": 2, "sweed_esub": 0.01}


def clean_pisa_codes(s: pd.Series, valid=(1, 2, 3, 4)) -> pd.Series:
    """Map PISA missing codes (5-9; or SPSS labels like 'N/A', 'Invalid',
    'Missing', 'No Response') to NaN; keep valid codes 1..4.

    Example:
        >>> clean_pisa_codes(pd.Series([1, 4, 7, 9])).tolist()
        [1.0, 4.0, nan, nan]
    """
    v = pd.to_numeric(s, errors="coerce")
    return v.where(v.isin(valid))


def clean_effort(s: pd.Series) -> pd.Series:
    """Effort thermometer: keep 1..10, everything else (2012 codes 97 N/A, 98 Invalid,
    99 Missing; 2018 codes 95, 97, 98, 99) becomes NaN. 10 = the most effort.

    Example:
        >>> clean_effort(pd.Series([1, 10, 11, 97, 99])).tolist()
        [1.0, 10.0, nan, nan, nan]
    """
    v = pd.to_numeric(s, errors="coerce").astype(float)
    return v.where(v.isin(list(range(1, 11))))


def load_pisa(
    cycle: int,
    path: str | None = None,
    grids: Sequence[str] = ("belonging", "discipline"),
    belonging9: bool | None = None,
    st87_path: str | None = None,
) -> pd.DataFrame:
    """Load a renamed PISA student extract from Parquet with pyarrow. Items are recoded 1..4 in
    questionnaire order (1 = strongly agree / every lesson) and all PISA missing
    codes are NaN. Adds 'grid_administered' (False for 2012 Forms A and UH,
    which did not carry the belonging grid ST87). EFFORT1 / EFFORT2 (2012 and
    2018) are cleaned to 1..10.

    2012 only: belonging9 adds happy, ideal, satisfied (ST87Q07-Q09) from the
    separately supplied row-aligned Parquet file. None adds available extra
    items, True requires them and False skips them.
    The derived file's ST87Q01-Q06 are checked against the extract.

    Example:
        >>> d = load_pisa(2012)  # doctest: +SKIP
        >>> screen_pisa(d, grid="belonging9")  # doctest: +SKIP
    """
    if cycle not in PISA_CODES:
        raise ValueError(f"Unsupported PISA cycle {cycle!r}")
    if isinstance(grids, str) or not grids or set(grids) - {"belonging", "discipline"}:
        raise ValueError("grids must select belonging and/or discipline")
    if belonging9 and (cycle != 2012 or "belonging" not in grids):
        raise ValueError("belonging9 requires the 2012 belonging grid")
    d = pd.read_parquet(path or PISA_EXTRACT.format(cycle=cycle))
    cols = [c for g in grids for c in (BELONGING if g == "belonging" else DISCIPLINE)]
    for c in cols:
        d[c] = clean_pisa_codes(d[c])
    for c in ("EFFORT1", "EFFORT2"):
        if c in d.columns:
            d[c] = clean_effort(d[c])
    if cycle == 2012:
        d["grid_administered"] = d["FORM"].isin(["StQ Form B", "StQ Form C"])
        if belonging9 is None and "belonging" in grids:
            belonging9 = bool(st87_path or PISA_2012_ST87) and os.path.exists(
                st87_path or PISA_2012_ST87
            )
        if belonging9:
            if not (st87_path or PISA_2012_ST87):
                raise ValueError("Provide st87_path for the nine-item grid")
            x = pd.read_parquet(st87_path or PISA_2012_ST87)
            if len(x) != len(d):
                raise ValueError("derived ST87 file and extract have different row counts")
            for i, n in enumerate(BELONGING, 1):
                a_, b_ = clean_pisa_codes(x[f"ST87Q0{i}"]).to_numpy(), d[n].to_numpy()
                if not np.array_equal(np.nan_to_num(a_, nan=-1), np.nan_to_num(b_, nan=-1)):
                    raise ValueError(f"derived ST87Q0{i} does not line up with extract column {n}")
            for q, n in zip(("07", "08", "09"), BELONGING_2012_EXTRA):
                d[n] = clean_pisa_codes(x[f"ST87Q{q}"]).to_numpy()
    else:
        d["grid_administered"] = True
    d.attrs = {
        "cycle": cycle,
        "pisa_codes": PISA_CODES.get(cycle, {}),
        "missing_codes": PISA_MISSING.get(cycle, {}),
        "scale": [1, 4],
        "agree": "low",
        "belonging_key": BELONGING_KEY,
    }
    return d


def screen_pisa(
    d: pd.DataFrame,
    grid: str = "belonging6",
    flag_mode: str = DEFAULT_FLAG_MODE,
    administered_only: bool = True,
    **kw,
) -> pd.DataFrame:
    """Screen the PISA belonging grid using the package preset.

    grid = "belonging6" (the six items common to 2012, 2015, 2018) or "belonging9"
    (2012 only: adds happy, ideal, satisfied). administered_only drops the rows
    whose belonging grid was not administered (2012 Forms A and UH). The effort flag
    is included when d has EFFORT1/EFFORT2 (2012, 2018). Keywords override defaults.

    Example:
        >>> res = screen_pisa(load_pisa(2018), flag_mode="ier")  # doctest: +SKIP
        >>> res.filter(like="_flag").sum()                        # doctest: +SKIP
    """
    from .screening import screen

    items, key = (
        (BELONGING, BELONGING_KEY) if grid == "belonging6" else (BELONGING9, BELONGING9_KEY)
    )
    if grid not in ("belonging6", "belonging9"):
        raise ValueError("grid must be 'belonging6' or 'belonging9'")
    missing = [c for c in items if c not in d.columns]
    if missing:
        raise ValueError(
            f"columns {missing} not in d (grid 'belonging9' exists for PISA 2012 only)"
        )
    if administered_only and "grid_administered" in d.columns:
        d = d[d["grid_administered"]]
    args = {**PISA_DEFAULTS, **kw}
    return screen(d, items, key=dict(key), scale=(1, 4), flag_mode=flag_mode, **args)
