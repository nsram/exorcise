"""exorcise.core - exorcise 0.1.0 (generated from r2_exorcise.py by r3_build_package.py). Built by CutScale.

exorcise = a pandas-and-numpy toolkit that ports N. Sriram's ITEMANAL utilities
(FASCII, REKEY, ALPHA, BETA (experimental), STOTAL, ITOTAL, SWEED, IWEED; his names are
kept unchanged) and adds careless / insufficient-effort response detectors for the
PISA loneliness analysis.

r2 = r1 plus Sriram's decisions of Fri Dec 11, 2026: ier is the default flag mode
(DEFAULT_FLAG_MODE); extreme-end avoidance stays a flag in both modes; in ier mode
the antonym detector is identical to ier (no fallback pairs), the fallback to the most
negative pairs exists only in cutscale mode; SWEED esub = 1% per country for PISA
(PISA_DEFAULTS); a separate self-report effort-thermometer flag (EFFORT1, EFFORT2;
PISA 2012 and 2018 only); and the full 9-item 2012 belonging grid (ST87Q01-Q09).

One Python module ("exorcise") with two parts.

PART A - SRIRAM'S ITEMANAL SUITE (ports). N. Sriram's Turbo Pascal item-analysis
utilities (Department of Social Work and Psychology, National University of
Singapore, c. 1991-1997): FASCII, REKEY, ALPHA, BETA (experimental), STOTAL,
ITOTAL, SWEED, IWEED. Names, rules, defaults and outputs follow his .pas sources
in originals/upload2 and his manual ITEMANAL.DOC. Interactive prompts are
replaced by function arguments. Where code and manual differ, the code wins and
the difference is noted in the docstring.

PART B - ADDED DETECTORS (NOT Sriram's). Six careless / insufficient-effort
responding detectors added by CutScale from published literature: long-string,
intra-individual response variability (IRV), psychometric antonyms,
acquiescence, extreme-end avoidance, Mahalanobis outlier distance; plus (r2) the
PISA self-report effort-thermometer flag (self-report, not timing). Each gives a
per-student score and a separate flag. There is no combined score.

Public API (small on purpose):
    screen(df, items, key=None, scale=(1, 4), methods="all", **cutoffs) -> DataFrame
    screen_pisa(d, grid="belonging6", flag_mode="ier", **kw) -> DataFrame   PISA defaults in one call
    items_report(df, items, key=None, scale=None, ...) -> dict
    rekey(df, key, scale, items=None) -> DataFrame
    methods() -> list[dict]          machine-readable registry
    load_pisa(cycle) -> DataFrame    PISA extract loader (missing codes -> NaN; 2012 gets the 9-item grid)
    clean_effort(series) -> Series   effort thermometer 1..10, other codes -> NaN
    read_fixed(...), read_key(...), read_set(...), fascii(...)   file helpers
    to_jsonable(obj)                 make any result json.dumps-safe
Sriram's ports are also public under his names: alpha, beta, stotal, itotal,
sweed, iweed.

Only pandas and numpy (plus the standard library) are used. Missing = NaN.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

__version__ = "0.1.0"
DEFAULT_FLAG_MODE = "ier"      # Sriram's decision, Dec 11, 2026: "ier (matches the package)"

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _as_float_matrix(df: pd.DataFrame, items: Sequence[str]) -> np.ndarray:
    return df.loc[:, list(items)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)


def _key_vector(key, items: Sequence[str]) -> np.ndarray:
    """Key as 1 (positive) / 0 (negative) per item. Accepts dict {item: 1/0} or
    a list aligned with items (the NFA.KEY layout)."""
    if key is None:
        return np.ones(len(items), dtype=int)
    if isinstance(key, dict):
        return np.array([int(key[c]) for c in items], dtype=int)
    k = [int(v) for v in key]
    if len(k) < len(items):
        raise ValueError("key has fewer entries than items")
    return np.array(k[: len(items)], dtype=int)


def to_jsonable(obj):
    """Convert results (DataFrame, Series, numpy, NaN) to plain JSON types.

    Example:
        >>> json.dumps(to_jsonable(screen(df, items)))  # doctest: +SKIP
    """
    if isinstance(obj, pd.DataFrame):
        recs = obj.reset_index().to_dict(orient="records")
        return {"attrs": to_jsonable(dict(obj.attrs)), "rows": to_jsonable(recs)}
    if isinstance(obj, pd.Series):
        return to_jsonable(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if obj is pd.NA or obj is None:
        return None
    return obj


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
        seg = carr[i + 1:]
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


# ---------------------------------------------------------------------------
# PART A - Sriram's ITEMANAL suite (faithful ports)
# ---------------------------------------------------------------------------

def read_fixed(path: str, n_items: int, item_start: int, item_width: int = 1,
               id_start: int = 1, id_width: int = 0, item_names: Sequence[str] | None = None,
               strip_id: bool = True) -> pd.DataFrame:
    """Read an ITEMANAL fixed-format file (the reader shared by REKEY, ALPHA,
    SWEED, IWEED, STOTAL, ITOTAL). Columns are 1-based as in the Pascal prompts.

    Rules (from the .pas readata procedures): one subject per line; trailing
    spaces are trimmed; a line shorter than item_width*n_items+item_start-1 is
    skipped; spaces inside an item field are ignored; a field containing '.'
    is missing (NaN). With id_width=0 the ID is the line count, as in SWEED.

    Example:
        >>> nfa = read_fixed("NFA.DTA", n_items=31, item_start=5, id_start=1, id_width=4)  # doctest: +SKIP
    """
    names = list(item_names) if item_names else [f"I{j + 1}" for j in range(n_items)]
    minlength = item_width * n_items + item_start - 1
    ids, rows = [], []
    with open(path, "rb") as fh:
        text = fh.read().decode("latin-1")
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.rstrip(" ")
        if len(line) < minlength:
            continue
        sid = line[id_start - 1: id_start - 1 + id_width] if id_width > 0 else str(len(rows) + 1)
        vals = []
        for j in range(n_items):
            a = item_start - 1 + j * item_width
            st = line[a: a + item_width].replace(" ", "")
            if "." in st or st == "":
                vals.append(np.nan)
            else:
                vals.append(float(int(st)))
        ids.append(sid.strip() if strip_id else sid)
        rows.append(vals)
    df = pd.DataFrame(rows, columns=names, index=pd.Index(ids, name="id"))
    return df


def write_fixed(df: pd.DataFrame, items: Sequence[str], id_width: int = 0, item_width: int = 1,
                decimals: int = 0) -> str:
    """Write rows the way REKEY/SWEED/IWEED write their output files:
    ID right-justified in id_width, each item right-justified in item_width,
    '.' for missing. decimals=3 mimics the newer IWEED (data:wideitem:3)."""
    out = []
    X = _as_float_matrix(df, items)
    for sid, row in zip(df.index, X):
        s = str(sid).rjust(id_width) if id_width > 0 else ""
        for v in row:
            if np.isnan(v):
                s += ".".rjust(item_width)
            elif decimals:
                s += f"{v:{item_width}.{decimals}f}"
            else:
                s += str(int(round(v))).rjust(item_width)
        out.append(s)
    return "\r\n".join(out) + "\r\n"


def read_key(path: str) -> list[int]:
    """Read a key file like NFA.KEY: 1 = positively keyed, 0 = negatively keyed,
    separated by spaces. REKEY reads to end of the first line (seekeoln)."""
    with open(path, "rb") as fh:
        first = fh.read().decode("latin-1").replace("\x1a", "").splitlines()[0]
    return [int(t) for t in first.split()]


def read_set(path: str) -> list[int]:
    """Read an item or subject list like NFA1.SET / NFA2.SET (1-based numbers,
    spaces, one or more lines). Duplicates are kept, as the Pascal does."""
    with open(path, "rb") as fh:
        txt = fh.read().decode("latin-1").replace("\x1a", " ")
    return [int(t) for t in txt.split()]


def fascii(text: str, nvar_in: int, nvar_out: int, field_out: int, ndec: int = 0,
           skip_lines: int = 0, skip_cols: int = 0, packed: bool = False, field_in: int = 0,
           seekeof_quirk: bool = False) -> str:
    r"""Port of FASCII ('Program sa', 5715f0de...), Sriram's ASCII-to-ASCII
    rectangular data formatter. Line-by-line replica of the Pascal main loop.

    Tokens are runs of characters in '!'..'+' or '-'..'~' (so space, comma,
    ASCII 0-32 and 127-255 separate values, as the manual says). Tokens that
    start at or left of column skip_cols are ignored; the first skip_lines
    lines are skipped. If packed, tokens are cut every field_in characters.
    Each value is written right-justified in field_out; an output line ends
    after nvar_out values or at the end of a case (nvar_in values); a case may
    span input lines. Code details the manual does not mention: decimals are
    TRUNCATED, not rounded (ndec=0 drops the point and what follows); every
    output line ends with a space; the file ends with an extra blank line.
    seekeof_quirk=True also drops each line's leading blanks before columns
    are counted (CutScale's reading of Turbo Pascal SeekEof; not tested in DOS).

    Example:
        >>> fascii("1.27 2 3\n4 5 6\n", nvar_in=3, nvar_out=3, field_out=2)
        ' 1 2 3 \n 4 5 6 \n\n'
    """
    cs = set(chr(c) for c in range(ord("!"), ord("+") + 1)) | set(chr(c) for c in range(ord("-"), ord("~") + 1))
    nd = ndec + 1 if ndec > 0 else 0
    text = text.split("\x1a")[0]
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")[skip_lines:]
    out, cur, nsofar = [], "", 0
    finish: dict[int, int] = {}
    ifield = field_in if packed else 0
    for line in lines:
        if seekeof_quirk:
            line = line.lstrip(" \t")
        if line.strip(" \t") == "":
            continue                      # seekeof skips blank lines
        start: dict[int, int] = {}
        nvarlin, count = 0, 0
        j = 1
        jin = line[0] in cs
        if j > skip_cols and jin:
            nvarlin += 1
            start[nvarlin] = j
            if packed:
                count = 1
        if jin and count == ifield and packed and j > skip_cols:
            finish[nvarlin] = j
            count = 0
        for j in range(2, len(line) + 1):
            las = jin
            jin = line[j - 1] in cs
            if jin and (not las or (packed and count == 0) or nvarlin == 0) and j > skip_cols:
                nvarlin += 1
                start[nvarlin] = j
            if jin and count < ifield and packed and j > skip_cols:
                count += 1
            if jin and count == ifield and packed and j > skip_cols:
                finish[nvarlin] = j
                count = 0
            if not jin and las and nvarlin > 0:
                finish[nvarlin] = j - 1
                if packed:
                    count = 0
            if j == len(line) and jin:
                finish[nvarlin] = j
                if packed:
                    count = 0
        for v in range(1, nvarlin + 1):
            st, crit = "", -1
            for ch in line[start[v] - 1: finish.get(v, start[v])]:
                if ch == ".":
                    crit = 0
                if crit >= 0 and ch != ".":
                    crit += 1
                if nd > crit:
                    st += ch
            cur += st.rjust(field_out)
            nsofar += 1
            if nsofar % nvar_out == 0 or nsofar == nvar_in:
                out.append(cur + " ")
                cur = ""
            if nsofar == nvar_in:
                nsofar = 0
    if cur:
        out.append(cur)
    return "\n".join(out) + "\n\n"


def rekey(df: pd.DataFrame, key, scale: tuple[int, int], items: Sequence[str] | None = None) -> pd.DataFrame:
    """REKEY port. Negatively keyed items (key 0) get
    newscore = Maxscale + Minscale - oldscore; key 1 items are unchanged;
    missing stays missing. No range check (as in REKEY.PAS: out-of-range typos
    pass through, which is how the manual says you spot them).

    Example:
        >>> raw = pd.DataFrame({"a": [1, 4], "b": [4, 1]})
        >>> rekey(raw, {"a": 1, "b": 0}, scale=(1, 4))["b"].tolist()
        [1.0, 4.0]
    """
    items = list(items) if items is not None else (list(key.keys()) if isinstance(key, dict) else list(df.columns))
    k = _key_vector(key, items)
    lo, hi = scale
    out = df.copy()
    X = _as_float_matrix(df, items)
    X[:, k == 0] = lo + hi - X[:, k == 0]
    for j, it in enumerate(items):
        out[it] = X[:, j]
    return out


def alpha(df: pd.DataFrame, items: Sequence[str] | None = None, version: str = "1997") -> dict:
    """ALPHA port: Cronbach's alpha = k/(k-1) * (1 - sum(item var)/var(total)).

    Code details (ALPHA.PAS, newer 15f48b8f... version, the default):
    subjects need >= 2 answered items (older 252545d5... version: >= 3);
    items need >= 3 answered subjects; a subject's total is prorated
    (sum * k / n answered); item and total variances divide by N (population).
    version="old" applies the older subject rule. Input should be rekeyed.

    Example:
        >>> alpha(rekey(raw, key, (1, 9)))["alpha"]  # doctest: +SKIP
    """
    items = list(items) if items is not None else list(df.columns)
    X = _as_float_matrix(df, items)
    nsub_min = 2 if version == "1997" else 3
    X = X[(~np.isnan(X)).sum(1) >= nsub_min]
    if X.shape[0] < 3:
        raise ValueError("ERROR: TOO FEW SUBJECTS")
    good = (~np.isnan(X)).sum(0) > 2
    if good.sum() < (2 if version == "1997" else 3):
        raise ValueError("ERROR: TOO FEW ITEMS")
    X = X[:, good]
    k = X.shape[1]
    n_ans = (~np.isnan(X)).sum(1)
    total = np.nansum(X, 1) * (k / n_ans)
    varia = np.nanvar(X, axis=0)
    vtot = total.var()
    a = (k / (k - 1)) * (1 - varia.sum() / vtot)
    return {"alpha": float(a), "n_items": int(k), "n_subjects": int(X.shape[0]),
            "items_used": [items[j] for j in np.nonzero(good)[0]], "version": version}


def beta(df: pd.DataFrame, items: Sequence[str] | None = None) -> dict:
    """BETA port - EXPERIMENTAL. Not in Sriram's archive listing; he is not sure
    what it is. Reconstructed from BETA.PAS (b70d08fb...).

    For each item pair (a, b) it builds the cross-table of response categories
    and takes information = ln(ENS_a * ENS_b / ENS_ab), where ENS = exp(entropy)
    ('effective number of states'). This equals H(a) + H(b) - H(a,b), the mutual
    information in nats; the diagonal is H(a). Then
    Beta = k/(k-1) * (1 - trace / sum of all cells), an alpha-like ratio
    without a linearity assumption.
    Differences from the Pascal: it took single characters '1'..'9' with no
    missing-value handling (max 64 items, 1024 rows); this port accepts any
    integer codes and drops rows with any missing item (listwise).

    Example:
        >>> beta(rekeyed, items)["beta"]  # doctest: +SKIP
    """
    items = list(items) if items is not None else list(df.columns)
    X = _as_float_matrix(df, items)
    X = X[~np.isnan(X).any(1)]
    k, N = len(items), X.shape[0]

    def H(counts):
        p = counts[counts > 0] / N
        return float(-(p * np.log(p)).sum())

    cats = [np.unique(X[:, j], return_inverse=True)[1] for j in range(k)]
    Hs = [H(np.bincount(c)) for c in cats]
    info = np.zeros((k, k))
    for a in range(k):
        for b in range(k):
            joint = cats[a] * (cats[b].max() + 1) + cats[b]
            info[a, b] = math.log(math.exp(Hs[a]) * math.exp(Hs[b]) / math.exp(H(np.bincount(joint))))
    tr, tot = np.trace(info), info.sum()
    b_ = (k / (k - 1)) * (1 - tr / tot) if tot != 0 else float("nan")
    return {"beta": float(b_), "information": info.round(6).tolist(), "n_used": int(N),
            "items": items, "experimental": True}


def stotal(df: pd.DataFrame, items: Sequence[str] | None = None, select: Sequence[int] | None = None) -> pd.DataFrame:
    """STOTAL port: subject totals, means and variances over selected items.

    select = 1-based item numbers into items (an NFA1.SET list); duplicates
    count twice, as in the Pascal. Subjects and items with no answers are
    dropped. total = sum * k / n answered (prorated); mean = total / k;
    variance = sum((mean - x)^2) / n answered. attrs hold the grand total mean,
    grand subject mean, and population variances of totals and means.
    Input should be rekeyed (manual).

    Example:
        >>> stotal(nfaswe, select=read_set("NFA1.SET")).attrs["grand_total_mean"]  # doctest: +SKIP
    """
    items = list(items) if items is not None else list(df.columns)
    sel = list(select) if select is not None else list(range(1, len(items) + 1))
    X = _as_float_matrix(df, [items[s - 1] for s in sel])
    gs = (~np.isnan(X)).sum(1) > 0
    gi = (~np.isnan(X)).sum(0) > 0
    X = X[gs][:, gi]
    k = X.shape[1]
    n = (~np.isnan(X)).sum(1)
    total = np.nansum(X, 1) * (k / n)
    means = total / k
    vars_ = np.nansum((means[:, None] - X) ** 2, 1) / n
    gtot = total.mean()
    vtot = ((total - gtot) ** 2).mean()
    out = pd.DataFrame({"subject_total": total, "subject_mean": means, "subject_variance": vars_},
                       index=df.index[gs])
    out.attrs = {"n_items": int(k), "n_subjects": int(len(out)),
                 "selected_items": [int(s) for s, g in zip(sel, gi) if g],
                 "grand_total_mean": float(gtot), "grand_subject_mean": float(gtot / k),
                 "var_subject_total": float(vtot), "var_subject_mean": float(vtot / (k * k))}
    return out


def itotal(df: pd.DataFrame, items: Sequence[str] | None = None, subjects: Sequence | None = None,
           id_as_int: bool = True) -> pd.DataFrame:
    """ITOTAL port: item totals, means and variances over selected subjects.

    subjects = list of subject IDs (an NFA2.SET list); IDs are matched as
    integers (ITOTAL.PAS uses val() on the ID field; IDs must be <= 32767).
    Items keep their original 1-based number. total = sum * N / n answered;
    mean = total / N; variance = sum((mean - x)^2) / n answered.
    Code quirks not in the manual: the subject list is read only up to
    'number of items' entries (loop bound j < nitem), and the 'Selected
    Subjects' header prints the list in list order, not file order.

    Example:
        >>> itotal(nfaiwe, subjects=read_set("NFA2.SET"))  # doctest: +SKIP
    """
    items = list(items) if items is not None else list(df.columns)
    d = df
    if subjects is not None:
        ids = pd.to_numeric(pd.Series(df.index.astype(str).str.strip(), index=df.index), errors="coerce") if id_as_int else pd.Series(df.index, index=df.index)
        want = set(int(s) for s in subjects) if id_as_int else set(subjects)
        d = df[ids.isin(want).to_numpy()]
    X = _as_float_matrix(d, items)
    gs = (~np.isnan(X)).sum(1) > 0
    gi = (~np.isnan(X)).sum(0) > 0
    X = X[gs][:, gi]
    N = X.shape[0]
    n = (~np.isnan(X)).sum(0)
    total = np.nansum(X, 0) * (N / n)
    means = total / N
    vars_ = np.nansum((means[None, :] - X) ** 2, 0) / n
    gtot = total.mean()
    vtot = ((total - gtot) ** 2).mean()
    idx = [j + 1 for j in np.nonzero(gi)[0]]
    out = pd.DataFrame({"item": [items[j - 1] for j in idx], "item_total": total, "item_mean": means,
                        "item_variance": vars_}, index=pd.Index(idx, name="item_index"))
    out.attrs = {"n_items": int(len(idx)), "n_subjects": int(N),
                 "selected_subjects": [str(s) for s in (subjects if subjects is not None else d.index[gs])],
                 "grand_item_total_mean": float(gtot), "grand_item_mean": float(gtot / N),
                 "var_item_total": float(vtot), "var_item_mean": float(vtot / (N * N))}
    return out


def sweed(df: pd.DataFrame, items: Sequence[str], key, scale: tuple[int, int], nsel: int = 2,
          esub: int | float = 5, sort: str = "auto") -> pd.DataFrame:
    """SWEED port - Sriram's 'bad subject' finder. Input is REKEYED data.

    Manual (ITEMANAL.DOC): "First Subjects are ordered in terms of rekeyed
    total scores. Then they are divided into a 1 or more groups (=number of
    vectors) ... Then a raw score (unrekeyed) profile for each group is got by
    averaging across relevant subjects. The raw score profile for each subject
    is correlated with each of the profiles computed earlier (correlations are
    made positive). These absolute correlations are averaged across the n
    comparison vectors (profiles) for each subject. This index is used to detect
    'bad' or highly idiosyncratic subjects (these folks will have low values)."

    Code details (SWEED.PAS, 152f381c...):
      * subjects with < 2 answered items are excluded (index '.');
      * ranking uses the MEAN of answered rekeyed items (totsum), ascending,
        with Sriram's exchange sort (ties keep its order; sort="pascal" forces
        it, "stable" uses a stable sort, "auto" = pascal up to 5,000 rows);
      * negatively keyed items are un-rekeyed: max + min - x;
      * groups are consecutive blocks of the ranked list of size
        floor(n/nsel); the last group also takes the remainder;
      * Pearson r per profile over items answered by the subject and present
        in the profile; a zero denominator adds 0 (so a straight-liner scores
        0, the worst); |r| summed and divided by nsel;
      * the esub lowest subjects are weeded. The manual says "Give a small
        number (say 5)". CutScale extension: esub may be a fraction in (0,1)
        meaning ceil(fraction * eligible subjects).
    Output: one row per subject: sweed_index (NaN if excluded), sweed_rank
    (1 = worst), sweed_weeded, sweed_excluded.

    Example:
        >>> sweed(nfa_dat, items, key=read_key("NFA.KEY"), scale=(1, 9), nsel=2, esub=5)  # doctest: +SKIP
    """
    items = list(items)
    k = _key_vector(key, items)
    lo, hi = scale
    X = _as_float_matrix(df, items)
    nsub, nitem = X.shape
    nans = (~np.isnan(X)).sum(1)
    bad_s = nans < 2
    bad_i = (~np.isnan(X)).sum(0) < 2
    nbads = int(bad_s.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        carr = np.where(bad_s, -99.0, np.nansum(X, 1) / np.maximum(nans, 1))
    _, ind = _sort(carr, sort)
    R = X.copy()
    R[:, k == 0] = lo + hi - R[:, k == 0]          # un-rekey -> raw
    lsub = nsub - nbads
    times, left = divmod(lsub, nsel)
    order = ind[nbads:]
    vectors = np.full((nsel, nitem), np.nan)
    for g in range(nsel):
        members = list(order[g * times:(g + 1) * times])
        if g == nsel - 1 and left > 0:
            members += list(order[nsel * times: nsel * times + left])
        M = R[members]
        with np.errstate(invalid="ignore", divide="ignore"):
            prof = np.nansum(M, 0) / (~np.isnan(M)).sum(0)
        prof[bad_i] = np.nan
        prof[(~np.isnan(M)).sum(0) == 0] = np.nan
        vectors[g] = prof
    pm = np.zeros(nsub)
    for g in range(nsel):
        r, ok = _pearson_rows(R, vectors[g])
        pm += np.abs(r)
    idx = pm / nsel
    carr2 = np.where(bad_s, -99.0, idx)
    s2, ind2 = _sort(carr2, sort)
    e = int(math.ceil(esub * lsub)) if isinstance(esub, float) and 0 < esub < 1 else int(esub)
    weeded = np.zeros(nsub, dtype=bool)
    weeded[ind2[nbads:nbads + e]] = True
    rank = np.empty(nsub, dtype=int)
    rank[ind2] = np.arange(1, nsub + 1)
    out = pd.DataFrame({"sweed_index": np.where(bad_s, np.nan, idx), "sweed_rank": rank,
                        "sweed_weeded": weeded, "sweed_excluded": bad_s}, index=df.index)
    out.attrs = {"method": "SWEED", "nsel": nsel, "esub": e, "n_subjects": int(lsub),
                 "n_items": int(nitem - bad_i.sum()), "sort": sort,
                 "index_order_worst_to_best": [str(df.index[i]) for i in ind2]}
    return out


def sweed_output(df: pd.DataFrame, items: Sequence[str], result: pd.DataFrame) -> pd.DataFrame:
    """The SWEED output data file: rekeyed data with weeded and excluded rows
    set to missing (rows are kept, as in NFASWE.DAT)."""
    out = df.copy()
    drop = (result["sweed_weeded"] | result["sweed_excluded"]).to_numpy()
    out.loc[drop, list(items)] = np.nan
    return out


def iweed(df: pd.DataFrame, items: Sequence[str], nsel: int = 1, esub: int = 2, sort: str = "pascal") -> pd.DataFrame:
    """IWEED port - item weeding. Input is REKEYED data.

    Manual: "IWEED generalizes the concept of item-total correlation. If you
    specify nvector=1 then what you have is item-total correlation ... For
    nvector>1, the index is an average correlation across profiles of item
    groups."

    Code details (IWEED.PAS newer e61e9a80...; same logic as older 4ee0a7ec...):
      * items and subjects need > 2 answered cells (SWEED uses >= 2);
      * items ranked by item mean, split into nsel consecutive groups;
      * each comparison vector is the subject's mean over answered items in a
        group (the item itself is included: uncorrected item-total r);
      * SIGNED Pearson r (not absolute, unlike SWEED), zero denominator adds 0;
      * the esub lowest items are weeded.
    Known Pascal bug: the per-subject counter array numb is sized MAXITEM=200
    but indexed by subject (up to 500); with > 200 subjects it overruns memory.
    The port sizes it correctly.
    Output: one row per item: iweed_index, iweed_rank (1 = worst), iweed_weeded,
    iweed_excluded.

    Example:
        >>> iweed(nfaswe, items, nsel=1, esub=2)  # doctest: +SKIP
    """
    items = list(items)
    X = _as_float_matrix(df, items)
    nsub, nitem = X.shape
    bad_s = (~np.isnan(X)).sum(1) <= 2
    bad_i = (~np.isnan(X)).sum(0) <= 2
    nbadi = int(bad_i.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        carr = np.where(bad_i, -99.0, np.nansum(X, 0) / (~np.isnan(X)).sum(0))
    _, ind = _sort(carr, sort)
    lite = nitem - nbadi
    times, left = divmod(lite, nsel)
    order = ind[nbadi:]
    vecs = np.full((nsel, nsub), np.nan)
    for g in range(nsel):
        members = list(order[g * times:(g + 1) * times])
        if g == nsel - 1 and left > 0:
            members += list(order[nsel * times: nsel * times + left])
        M = X[:, members]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.nansum(M, 1) / (~np.isnan(M)).sum(1)
        v[bad_s] = np.nan
        vecs[g] = v
    pm = np.zeros(nitem)
    for g in range(nsel):
        r, ok = _pearson_rows(X.T, vecs[g])
        pm += r
    idx = pm / nsel
    carr2 = np.where(bad_i, -99.0, idx)
    _, ind2 = _sort(carr2, sort)
    weeded = np.zeros(nitem, dtype=bool)
    weeded[ind2[nbadi:nbadi + esub]] = True
    rank = np.empty(nitem, dtype=int)
    rank[ind2] = np.arange(1, nitem + 1)
    out = pd.DataFrame({"item_index": np.arange(1, nitem + 1), "iweed_index": np.where(bad_i, np.nan, idx),
                        "iweed_rank": rank, "iweed_weeded": weeded, "iweed_excluded": bad_i},
                       index=pd.Index(items, name="item"))
    out.attrs = {"method": "IWEED", "nsel": nsel, "esub": esub, "n_subjects": int(nsub - bad_s.sum()),
                 "n_items": int(lite)}
    return out


# ---------------------------------------------------------------------------
# PART B - ADDED detectors (CutScale, not Sriram's)
# ---------------------------------------------------------------------------

def _gammainc_lower_reg(a: float, x: float) -> float:
    if x <= 0:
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
        return s * math.exp(-x + a * math.log(x) - gln)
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
    return 1 - math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution (stdlib only)."""
    return 1.0 - _gammainc_lower_reg(df / 2.0, x / 2.0)


def chi2_ppf(q: float, df: int) -> float:
    """Chi-square quantile by bisection (stdlib only). chi2_ppf(.999, 6) ~ 22.458."""
    lo, hi = 0.0, max(1.0, df * 10.0 + 100)
    for _ in range(200):
        mid = (lo + hi) / 2
        if _gammainc_lower_reg(df / 2.0, mid / 2.0) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def chi2_sf_vec(x: np.ndarray, df: int) -> np.ndarray:
    """Vectorised chi-square upper tail via the lower-gamma series (numpy only).
    Values beyond 400 return 0; NaN stays NaN."""
    x = np.asarray(x, dtype=float)
    a = df / 2.0
    h = np.where(np.isnan(x), 0.0, np.clip(x, 0, 400)) / 2.0
    term = np.ones_like(h) / a
    s = term.copy()
    for n in range(1, 1200):
        term = term * h / (a + n)
        s = s + term
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log(s) - h + a * np.log(np.where(h > 0, h, 1.0)) - math.lgamma(a)
        p = np.where(h > 0, np.exp(logp), 0.0)
    sf = np.clip(1.0 - p, 0.0, 1.0)
    sf[x > 400] = 0.0
    sf[np.isnan(x)] = np.nan
    return sf


def _pct_flags(scores: np.ndarray, threshold, percentile: float, direction: str):
    """ier's threshold_flags/resolve_threshold rule. With an absolute threshold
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
    cut = 0.0 if obs.size == 0 else float(np.percentile(obs, percentile))
    with np.errstate(invalid="ignore"):
        f = s_ > cut if direction == "high" else s_ < cut
    return f & ~np.isnan(s_), cut


def _longstring(X: np.ndarray, na_rm: bool = True) -> np.ndarray:
    """Longest run of identical answers. na_rm=True (ier default) drops missing
    cells first, so a run continues across a skipped item; na_rm=False ends a
    run at a missing cell (R careless rle behaviour). No answers -> 0 (ier)."""
    valid = ~np.isnan(X)
    if na_rm:
        order = np.argsort(~valid, axis=1, kind="stable")
        X = np.take_along_axis(X, order, 1)
        valid = np.take_along_axis(valid, order, 1)
    n, k = X.shape
    best = np.zeros(n)
    run = np.zeros(n)
    for j in range(k):
        same = (X[:, j] == X[:, j - 1]) & valid[:, j] & valid[:, j - 1] if j > 0 else np.zeros(n, bool)
        run = np.where(~valid[:, j], 0, np.where(same, run + 1, 1))
        best = np.maximum(best, run)
    return best


def _item_corr(X: np.ndarray, mode: str) -> np.ndarray:
    if mode == "pairwise":
        return pd.DataFrame(X).corr().to_numpy()
    # ier "complete": np.corrcoef semantics - an item with ANY missing value
    # gets NaN correlations, so it can never enter a pair.
    if X.shape[0] < 2:
        return np.full((X.shape[1], X.shape[1]), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(X, rowvar=False)


def _antonym_pairs(C: np.ndarray, critval: float, fallback: bool, min_pairs: int, max_pairs: int):
    """ier pair rule: lower-triangle pairs (i > j) with r <= critval.
    CutScale option fallback=True: if fewer than min_pairs qualify, take the
    most negative pairs (cap max_pairs), Goldberg's top-30 rule as reported by
    Meade & Craig (2012)."""
    ri, ci = np.tril_indices(C.shape[0], k=-1)
    r = C[ri, ci]
    sel = (r <= critval) & np.isfinite(r)
    rule = f"r <= {critval} (ier rule)"
    if fallback and sel.sum() < min_pairs:
        neg = np.nonzero((r < 0) & np.isfinite(r))[0]
        neg = neg[np.argsort(r[neg], kind="stable")][:max_pairs]
        sel = np.zeros(len(r), bool)
        sel[neg] = True
        rule = (f"CutScale fallback: fewer than {min_pairs} pairs had r <= {critval}; "
                f"used the {int(sel.sum())} most negative pairs (cap {max_pairs})")
    return np.stack((ri[sel], ci[sel]), axis=1), r[sel], rule


def _psychant_scores(X: np.ndarray, pairs: np.ndarray, pairwise: bool):
    """ier _compute_person_scores: within-person r between left and right items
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


def _mahal_d2(X: np.ndarray):
    """ier _compute_mahalanobis_distance (squared): complete cases only; mean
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


# Defaults per flag mode. "ier" mirrors the insufficient-effort package
# (v1.14.0) *_flag defaults; "cutscale" is CutScale's fixed-rule alternative.
_FLAG_DEFAULTS = {
    "ier": {"longstring_threshold": None, "longstring_percentile": 95.0,
            "irv_threshold": None, "irv_percentile": 5.0,
            "psychant_threshold": None, "psychant_percentile": 95.0, "psychant_fallback": False,
            "acquiescence_threshold": None, "acquiescence_percentile": 95.0,
            "extreme_threshold": None, "extreme_percentile": 5.0,
            "confidence": 0.95, "min_answered": 1,
            "effort_cols": ("EFFORT1", "EFFORT2"), "effort_low_max": 3},
    "cutscale": {"longstring_threshold": "k", "irv_threshold": 0.0, "psychant_threshold": 1e-12,
                 "psychant_fallback": True, "item_correlations": "pairwise", "acquiescence_rule": "agree_both_all",
                 "extreme_threshold": 0.0, "confidence": 0.999, "min_answered": "half"},
}
# NOTE on the two modes (Sriram, Dec 11, 2026):
#  * psychant: "ier" mode is identical to ier (item_correlations="complete", no fallback). On PISA
#    it finds 0 pairs (no pair reaches -0.60) and flags 0 students. "cutscale" mode keeps the
#    fallback to the most negative pairs (3..30 pairs) with pairwise correlations.
#  * extreme-end avoidance is a flag in BOTH modes. In "ier" mode its cutoff is the exclusive 5th
#    percentile; on PISA that percentile is 0, so it flags 0 students.
#  * the effort flag does not depend on the mode (one fixed rule, same in both).

_REGISTRY = [
    {"name": "sweed", "origin": "Sriram", "source": "SWEED.PAS (152f381c...), ITEMANAL.DOC",
     "purpose": "Bad-subject finder: mean |r| between a subject's raw profile and the raw mean profiles of nsel score-ranked groups. Low = idiosyncratic.",
     "params": {"sweed_nsel": 2, "sweed_esub": 5, "sweed_sort": "auto"}, "needs_key": True,
     "columns": ["sweed_index", "sweed_rank", "sweed_flag"], "ier_equivalent": "none (nsel=1 equals |ier.person_total| where both defined)"},
    {"name": "longstring", "origin": "added", "source": "Johnson (2005) via Meade & Craig (2012); Curran (2016); ier.longstring_scores",
     "purpose": "Longest run of identical consecutive answers in grid order.",
     "params": {"longstring_na_rm": True, "longstring_threshold": None, "longstring_percentile": 95.0},
     "columns": ["longstring", "longstring_flag"], "ier_equivalent": "longstring_flag"},
    {"name": "irv", "origin": "added", "source": "Dunn et al. (2018); ier.irv",
     "purpose": "Within-person population SD across the grid (raw answers). Low = little variation.",
     "params": {"irv_threshold": None, "irv_percentile": 5.0}, "columns": ["irv", "irv_flag"], "ier_equivalent": "irv_flag"},
    {"name": "psychant", "origin": "added", "source": "Goldberg/Johnson (2005) via Meade & Craig (2012); Curran (2016); Huang et al. (2012); ier.psychant",
     "purpose": "Within-person r across strongly negatively correlated item pairs. Careful = negative.",
     "params": {"psychant_critval": -0.60, "item_correlations": "complete", "psychant_threshold": None,
                "psychant_percentile": 95.0, "psychant_fallback": False, "psychant_min_pairs": 3, "psychant_max_pairs": 30},
     "columns": ["psychant", "psychant_npairs", "psychant_flag"], "ier_equivalent": "psychant_flag"},
    {"name": "acquiescence", "origin": "added", "source": "ier.acquiescence (balanced pairs); agree-both rule is CutScale's",
     "purpose": "ier score: mean of (positive+negative)/2 over answered pairs, rescaled to 0-1 (0.5 = no bias). Also acq_both_share: share of (positive, negative) pairs both agreed.",
     "params": {"agree": "high", "acquiescence_pairs": None, "acquiescence_threshold": None, "acquiescence_percentile": 95.0},
     "needs_key": True, "columns": ["acquiescence", "acq_both_share", "acquiescence_flag"], "ier_equivalent": "acquiescence_flag"},
    {"name": "extreme", "origin": "added", "source": "ier.u3_poly / response_pattern['extreme'], ier.midpoint_responding; avoidance flag is CutScale's",
     "purpose": "Share of answers at the scale endpoints (U3) and at the exact midpoint; flag = endpoint avoidance (low tail).",
     "params": {"extreme_threshold": None, "extreme_percentile": 5.0},
     "columns": ["extreme_share", "midpoint_share", "extreme_avoid_flag"], "ier_equivalent": "u3_poly (score only; ier flags the high tail)"},
    {"name": "mahalanobis", "origin": "added", "source": "Meade & Craig (2012); Curran (2016); Niessen et al. (2016); ier.mahad",
     "purpose": "Mahalanobis distance of a complete response vector from the (group) mean; flag D > sqrt(chi2 quantile(confidence, k)).",
     "params": {"confidence": 0.95, "group": None}, "columns": ["mahal_d", "mahal_d2", "mahal_p", "mahal_flag"],
     "ier_equivalent": "mahad(flag=True, method='chi2')"},
    {"name": "effort", "origin": "added", "source": "PISA effort thermometer (OECD 2019, PISA 2018 Vol I Annex A8; OECD 2022 working paper 'Developing measures of engagement in PISA'); cutoff 1-3 = low effort from ACER Snapshots issue 20 (2025). Self-report, NOT timing.",
     "purpose": "Self-reported effort on the PISA test (1-10). Flag = EFFORT1 <= 3 (low). effort_gap = EFFORT2 - EFFORT1 is a score only.",
     "params": {"effort_cols": ["EFFORT1", "EFFORT2"], "effort_low_max": 3},
     "columns": ["effort_real", "effort_hyp", "effort_gap", "effort_low_flag"], "ier_equivalent": "none"},
]

_PORTS = [
    {"name": "fascii", "origin": "Sriram", "purpose": "ASCII-to-ASCII rectangular data formatter", "source": "FASCII ('Program sa', 5715f0de...)"},
    {"name": "rekey", "origin": "Sriram", "purpose": "Reverse negatively keyed items: max+min-x", "source": "REKEY.PAS (d94fa278...)"},
    {"name": "alpha", "origin": "Sriram", "purpose": "Cronbach's alpha with prorated totals", "source": "ALPHA.PAS (15f48b8f..., older 252545d5...)"},
    {"name": "beta", "origin": "Sriram (EXPERIMENTAL, provenance unknown)", "purpose": "Entropy/mutual-information analogue of alpha", "source": "BETA.PAS (b70d08fb...)"},
    {"name": "stotal", "origin": "Sriram", "purpose": "Subject totals, means, variances", "source": "STOTAL.PAS (3170279f...)"},
    {"name": "itotal", "origin": "Sriram", "purpose": "Item totals, means, variances over chosen subjects", "source": "ITOTAL.PAS (2c14b33a...)"},
    {"name": "iweed", "origin": "Sriram", "purpose": "Item weeding by (generalised) item-total r", "source": "IWEED.PAS (e61e9a80..., older 4ee0a7ec...)"},
]


def methods() -> list[dict]:
    """Machine-readable registry of screen() detectors and items_report() ports,
    with parameter defaults (ier flag mode) and output columns.

    Example:
        >>> [m["name"] for m in methods() if m["origin"] == "added"]
        ['longstring', 'irv', 'psychant', 'acquiescence', 'extreme', 'mahalanobis', 'effort']
    """
    out = [dict(m, kind="screen") for m in _REGISTRY] + \
          [dict(m, kind="items_report/port", params={}, columns=[]) for m in _PORTS]
    out.append({"name": "flag_modes", "kind": "info", "origin": "info", "params": _FLAG_DEFAULTS,
                "purpose": "screen(flag_mode='ier') (default, DEFAULT_FLAG_MODE) mirrors ier flag defaults; 'cutscale' uses fixed rules and the antonym fallback."})
    out.append({"name": "flag_full_grid_identical", "kind": "info", "origin": "info", "params": {"flag_full_grid_identical": False},
                "purpose": "Optional (off by default). In ier mode, also set longstring_flag and irv_flag for every student whose answers on the full grid are all identical. Fixes the gap where ier's exclusive percentile lands on the maximum run (k) or IRV 0 and flags nobody."})
    return json.loads(json.dumps(out))


def screen(df: pd.DataFrame, items: Sequence[str], key=None, scale: tuple[int, int] = (1, 4),
           methods: str | Iterable[str] = "all", group: str | None = None, flag_mode: str = DEFAULT_FLAG_MODE,
           flag_full_grid_identical: bool = False, **cutoffs) -> pd.DataFrame:
    """Per-student screening. One row per input row; for each method a score
    column and a separate boolean flag column. NO combined score.

    df: raw answers AS PRESENTED (not rekeyed); NaN = missing / not administered.
    items: grid columns in questionnaire order. key: dict or list of 1/0
    (1 = positively keyed); needed by sweed and by the paired acquiescence
    score. scale: (min, max). group: optional column; sweed and mahalanobis are
    computed within groups (e.g. country). Antonym pairs are found on the whole df.

    Flag modes: "ier" is the DEFAULT. In ier mode the antonym detector is identical to ier (complete-case
    item correlations, pairs need r <= -0.60, no fallback), so it can flag nobody (on PISA it does not
    find a single pair). In "cutscale" mode it falls back to the most negative pairs. Extreme-end avoidance
    is a flag in both modes. The effort flag (EFFORT1 <= 3, columns EFFORT1/EFFORT2 of df, 1-10 scale) is
    the same in both modes and does not use the items grid; without those columns it is skipped (all
    False, NaN scores).

    Scores for the six added detectors reproduce ier (insufficient-effort
    1.14.0): longstring_scores, irv, psychant, acquiescence, u3_poly,
    midpoint_responding, mahad. flag_mode="ier" (default) also reproduces
    ier's flag defaults: 95th/5th percentile cutoffs (exclusive) unless an
    absolute *_threshold is given (inclusive), and mahad's chi-square flag
    at confidence=0.95. flag_mode="cutscale" switches to CutScale's fixed
    rules (whole-grid long-string, IRV = 0, psychant > 0 with fallback pairs,
    agree with every answered item, no endpoint used, confidence 0.999),
    each needing at least ceil(k/2) answers. Any default can be overridden by
    keyword (see methods()). Other options: longstring_na_rm (True = ier),
    psychant_critval=-0.60, item_correlations="complete"|"pairwise" (ier's
    "complete" drops any item that has a missing value, so with PISA missing
    data it finds no pairs; cutscale mode uses "pairwise"),
    agree="high"|"low" (which end of the scale means agree; "low" mirrors the
    scale before the acquiescence score, as for PISA 1 = strongly agree),
    acquiescence_pairs=[(pos, neg), ...], sweed_nsel=2, sweed_esub=5 (count per
    group, or fraction in (0,1)), sweed_sort="auto".
    A flag is False when its score is NaN.

    flag_full_grid_identical (default False; added by CutScale at Sriram's request, Dec 11, 2026):
    when True and flag_mode="ier", longstring_flag and irv_flag are also set for every student whose
    answers on the full grid are all identical (all k items answered, all the same value). Gap it fixes:
    ier's percentile flags are exclusive (> P95, < P5). When many students give identical answers, the
    percentile lands on the maximum long-string (k) or the minimum IRV (0), and no identical-answer
    student is flagged. In the PISA injection study (r3-phase2-report.md) ier mode caught 0% of planted
    straight-liners. In "cutscale" mode the option changes nothing, because the fixed rules already flag
    these students. It adds no new column and no combined score.

    Example:
        >>> d = pd.DataFrame({"a": [1, 2, 4], "b": [1, 3, 1], "c": [1, 2, 4]})
        >>> screen(d, ["a", "b", "c"], key=[1, 0, 1], scale=(1, 4), methods=["longstring"],
        ...        longstring_threshold=3)["longstring_flag"].tolist()
        [True, False, False]
    """
    items = list(items)
    allm = [m["name"] for m in _REGISTRY]
    ms = allm if methods == "all" else ([methods] if isinstance(methods, str) else list(methods))
    unknown = set(ms) - set(allm)
    if unknown:
        raise ValueError(f"unknown methods {sorted(unknown)}; see methods()")
    if flag_mode not in _FLAG_DEFAULTS:
        raise ValueError("flag_mode must be 'ier' or 'cutscale'")
    k = len(items)
    c = {**_FLAG_DEFAULTS["ier"], **_FLAG_DEFAULTS[flag_mode], **cutoffs}
    if c.get("longstring_threshold") == "k":
        c["longstring_threshold"] = k
    if c.get("min_answered") == "half":
        c["min_answered"] = int(math.ceil(k / 2))
    lo, hi = scale
    X = _as_float_matrix(df, items)
    nans = (~np.isnan(X)).sum(1)
    few = nans < c["min_answered"]
    out = pd.DataFrame(index=df.index)
    out["n_answered"] = nans
    attrs = {"items": items, "scale": [lo, hi], "methods": ms, "group": group, "flag_mode": flag_mode,
             "version": __version__, "params": {kk: v for kk, v in c.items() if not callable(v)}, "cutoffs_used": {}}
    kv = _key_vector(key, items) if key is not None else None
    cu = attrs["cutoffs_used"]

    if "longstring" in ms:
        L = _longstring(X, na_rm=c.get("longstring_na_rm", True))
        Ls = np.where(few & (nans > 0), np.nan, L) if flag_mode == "cutscale" else L
        out["longstring"] = L
        out["longstring_flag"], cu["longstring"] = _pct_flags(Ls, c["longstring_threshold"], c["longstring_percentile"], "high")
    if "irv" in ms:
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.nansum(X, 1) / nans
            sd = np.sqrt(np.nansum((X - mu[:, None]) ** 2, 1) / nans)
        sd[nans == 0] = np.nan
        out["irv"] = sd
        out["irv_flag"], cu["irv"] = _pct_flags(np.where(few, np.nan, sd), c["irv_threshold"], c["irv_percentile"], "low")
    if "psychant" in ms:
        C = _item_corr(X, c.get("item_correlations", "complete"))
        pairs, pr, rule = _antonym_pairs(C, c.get("psychant_critval", -0.60), c["psychant_fallback"],
                                         c.get("psychant_min_pairs", 3), c.get("psychant_max_pairs", 30))
        r, diag = _psychant_scores(X, pairs, c.get("item_correlations", "complete") == "pairwise")
        out["psychant"] = r
        out["psychant_npairs"] = diag
        out["psychant_flag"], cu["psychant"] = _pct_flags(np.where(few, np.nan, r), c["psychant_threshold"], c["psychant_percentile"], "high")
        attrs["psychant_pairs"] = [[items[i], items[j], round(float(v), 4)] for (i, j), v in zip(pairs, pr)]
        attrs["psychant_rule"] = rule
    if "acquiescence" in ms:
        Xa = X if c.get("agree", "high") == "high" else (lo + hi - X)
        rng = hi - lo
        if c.get("acquiescence_pairs"):
            pos = {it: j for j, it in enumerate(items)}
            P = [pos[p] for p, q in c["acquiescence_pairs"]]
            N = [pos[q] for p, q in c["acquiescence_pairs"]]
        elif kv is not None:
            P0, N0 = list(np.nonzero(kv == 1)[0]), list(np.nonzero(kv == 0)[0])
            m_ = min(len(P0), len(N0))
            P, N = P0[:m_], N0[:m_]
        else:
            P = N = None
        with np.errstate(invalid="ignore", divide="ignore"):
            if P:
                pm = (Xa[:, P] + Xa[:, N]) / 2
                cntp = (~np.isnan(pm)).sum(1)
                raw = np.nansum(pm, 1) / cntp
            else:
                raw = np.nansum(Xa, 1) / nans
            acq = np.clip((raw - lo) / rng, 0.0, 1.0)
        out["acquiescence"] = acq
        attrs["acquiescence_pairs"] = [[items[p], items[q]] for p, q in zip(P, N)] if P else "all items (ier simple mode)"
        if kv is not None:
            mid = (lo + hi) / 2
            agreed = Xa > mid
            ans = ~np.isnan(X)
            Pm, Nm = kv == 1, kv == 0
            np_, nn_ = ans[:, Pm].sum(1), ans[:, Nm].sum(1)
            ap, an = (agreed & ans)[:, Pm].sum(1), (agreed & ans)[:, Nm].sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                both = (ap * an) / (np_ * nn_)
            both = np.where((np_ > 0) & (nn_ > 0), both, np.nan)
        else:
            both = np.full(len(X), np.nan)
        out["acq_both_share"] = both
        if c.get("acquiescence_rule") == "agree_both_all":
            out["acquiescence_flag"], cu["acquiescence"] = _pct_flags(np.where(few, np.nan, both), 1.0, 95.0, "high")
        else:
            out["acquiescence_flag"], cu["acquiescence"] = _pct_flags(np.where(few, np.nan, acq), c["acquiescence_threshold"], c["acquiescence_percentile"], "high")
    if "extreme" in ms:
        with np.errstate(invalid="ignore", divide="ignore"):
            ext = ((X == lo) | (X == hi)).sum(1) / nans
            mp = (X == (lo + hi) / 2).sum(1) / nans
        out["extreme_share"] = ext
        out["midpoint_share"] = mp
        out["extreme_avoid_flag"], cu["extreme"] = _pct_flags(np.where(few, np.nan, ext), c["extreme_threshold"], c["extreme_percentile"], "low")
    if "effort" in ms:
        ecols = tuple(c.get("effort_cols", ("EFFORT1", "EFFORT2")))
        lowmax = c.get("effort_low_max", 3)
        if all(col in df.columns for col in ecols):
            e1, e2 = clean_effort(df[ecols[0]]).to_numpy(), clean_effort(df[ecols[1]]).to_numpy()
            out["effort_real"], out["effort_hyp"], out["effort_gap"] = e1, e2, e2 - e1
            with np.errstate(invalid="ignore"):
                out["effort_low_flag"] = (e1 <= lowmax) & ~np.isnan(e1)
            cu["effort"] = {"low_if_effort_real_at_most": lowmax}
        else:
            for col in ("effort_real", "effort_hyp", "effort_gap"):
                out[col] = np.nan
            out["effort_low_flag"] = False
            attrs["effort"] = f"skipped: columns {list(ecols)} not in df (PISA 2015 has no effort thermometer)"
    groups = [(None, np.ones(len(df), dtype=bool))] if group is None else \
        [(g, (df[group] == g).to_numpy()) for g in pd.unique(df[group])]
    if "mahalanobis" in ms:
        conf = c["confidence"]
        crit = chi2_ppf(conf, k)
        d2 = np.full(len(df), np.nan)
        for g, m in groups:
            d2[m] = _mahal_d2(X[m])
        out["mahal_d"] = np.sqrt(d2)
        out["mahal_d2"] = d2
        out["mahal_p"] = chi2_sf_vec(d2, k)
        with np.errstate(invalid="ignore"):
            out["mahal_flag"] = np.sqrt(d2) > math.sqrt(crit)
        cu["mahalanobis_d"] = round(math.sqrt(crit), 6)
    if "sweed" in ms:
        if kv is None:
            out["sweed_index"] = np.nan
            out["sweed_rank"] = np.nan
            out["sweed_flag"] = False
            attrs["sweed"] = "skipped: needs key (manual: use SWEED only if both kinds of items are present)"
        else:
            R = rekey(df.loc[:, items], list(kv), scale, items)
            si = np.full(len(df), np.nan)
            sr = np.full(len(df), np.nan)
            sf = np.zeros(len(df), dtype=bool)
            for g, m in groups:
                sub = R[m]
                if (((~sub.isna()).sum(axis=1)) >= 2).sum() < c.get("sweed_nsel", 2) * 2:
                    continue
                res = sweed(sub, items, list(kv), scale, nsel=c.get("sweed_nsel", 2),
                            esub=c.get("sweed_esub", 5), sort=c.get("sweed_sort", "auto"))
                si[m] = res["sweed_index"].to_numpy()
                sr[m] = res["sweed_rank"].to_numpy()
                sf[m] = res["sweed_weeded"].to_numpy()
            out["sweed_index"] = si
            out["sweed_rank"] = sr
            out["sweed_flag"] = sf
    if flag_full_grid_identical and flag_mode == "ier":
        with np.errstate(invalid="ignore"):
            full_identical = (nans == k) & (X == X[:, [0]]).all(1) if k else np.zeros(len(df), bool)
        for col in ("longstring_flag", "irv_flag"):
            if col in out.columns:
                out[col] = out[col].to_numpy(bool) | full_identical
        attrs["full_grid_identical_added"] = int(full_identical.sum())
    attrs["flag_full_grid_identical"] = bool(flag_full_grid_identical)
    out.attrs = to_jsonable(attrs)
    return out


def items_report(df: pd.DataFrame, items: Sequence[str], key=None, scale: tuple[int, int] | None = None,
                 iweed_nsel: int = 1, iweed_esub: int = 0, subjects: Sequence | None = None,
                 alpha_version: str = "1997") -> dict:
    """Item-level report from Sriram's ports. df holds RAW answers; if key and
    scale are given the data are rekeyed first (REKEY), as the manual requires
    for ALPHA, STOTAL and IWEED. Returns a JSON-ready dict with alpha, beta
    (EXPERIMENTAL), ITOTAL item totals/means/variances, the IWEED index, and the
    STOTAL summary.

    Example:
        >>> rep = items_report(raw, items, key=[0, 1, 0], scale=(1, 9))  # doctest: +SKIP
        >>> rep["alpha"]["alpha"]  # doctest: +SKIP
    """
    items = list(items)
    d = rekey(df, key, scale, items) if (key is not None and scale is not None) else df
    rep = {"n_rows": int(len(d)), "items": items, "rekeyed": key is not None and scale is not None}
    try:
        rep["alpha"] = alpha(d, items, version=alpha_version)
    except ValueError as e:
        rep["alpha"] = {"error": str(e)}
    rep["beta_experimental"] = beta(d, items)
    it = itotal(d, items, subjects=subjects)
    rep["itotal"] = {"summary": it.attrs, "rows": it.reset_index().to_dict(orient="records")}
    iw = iweed(d, items, nsel=iweed_nsel, esub=iweed_esub, sort="pascal" if len(items) <= 5000 else "stable")
    rep["iweed"] = {"summary": iw.attrs, "rows": iw.reset_index().to_dict(orient="records")}
    st = stotal(d, items)
    rep["stotal_summary"] = st.attrs
    return to_jsonable(rep)


# ---------------------------------------------------------------------------
# PISA loader (missing codes -> NaN)
# ---------------------------------------------------------------------------

# Path pattern of a PISA student extract (one row per student, v9 column names). Set it, or pass path=.
PISA_EXTRACT = os.environ.get("EXORCISE_PISA_EXTRACT", "v9_stu_{cycle}.parquet")
# Optional derived 2012 file with ST87Q01-Q09 (row-aligned with the 2012 extract). Set it, or pass st87_path=.
PISA_2012_ST87 = os.environ.get("EXORCISE_PISA2012_ST87", "")
BELONGING = ["outsider", "friends", "belong", "awkward", "liked", "lonely"]
BELONGING_2012_EXTRA = ["happy", "ideal", "satisfied"]          # ST87Q07, Q08, Q09 (2012 only)
BELONGING9 = BELONGING + BELONGING_2012_EXTRA                   # the full 2012 paper grid, questionnaire order
DISCIPLINE = ["dis_listen", "dis_noise", "dis_wait", "dis_work", "dis_start"]
PISA_CODES = {
    2012: {"belonging": dict(zip(BELONGING, [f"ST87Q0{i}" for i in range(1, 7)])),
           "belonging_extra_2012_only": dict(zip(BELONGING_2012_EXTRA, ["ST87Q07", "ST87Q08", "ST87Q09"])),
           "discipline": dict(zip(DISCIPLINE, [f"ST81Q0{i}" for i in range(1, 6)])),
           "effort": {"EFFORT1": "CLCUSE301", "EFFORT2": "CLCUSE302", "DEFFORT": "DEFFORT (= EFFORT2 - EFFORT1)"}},
    2015: {"belonging": dict(zip(BELONGING, [f"ST034Q0{i}TA" for i in range(1, 7)])),
           "discipline": dict(zip(DISCIPLINE, [f"ST097Q0{i}TA" for i in range(1, 6)])),
           "effort": None},
    2018: {"belonging": dict(zip(BELONGING, [f"ST034Q0{i}TA" for i in range(1, 7)])),
           "discipline": dict(zip(DISCIPLINE, [f"ST097Q0{i}TA" for i in range(1, 6)])),
           "effort": {"EFFORT1": "EFFORT1", "EFFORT2": "EFFORT2"}},
}
# Key so that REKEYED high = more belonging (PISA coding is 1 strongly agree .. 4 strongly disagree):
# negative-worded items (outsider, awkward, lonely) are 1 = keep; positive-worded are 0 = reverse.
# ST87Q07-Q09 (happy, ideal, satisfied) are positively worded ("I feel happy at school", "Things are ideal in
# my school", "I am satisfied with my school"), so they are 0 = reverse, like friends / belong / liked.
# The PISA 2012 codebook gives no item direction; the direction comes from the wording on the paper form.
BELONGING_KEY = {"outsider": 1, "friends": 0, "belong": 0, "awkward": 1, "liked": 0, "lonely": 1}
BELONGING9_KEY = {**BELONGING_KEY, "happy": 0, "ideal": 0, "satisfied": 0}
PISA_MISSING = {2012: {7: "N/A (not administered)", 8: "Invalid", 9: "Missing"},
                2015: {5: "Valid Skip", 6: "Not Reached", 7: "Not Applicable", 8: "Invalid", 9: "No Response"},
                2018: {5: "Valid Skip", 7: "Not Applicable", 8: "Invalid", 9: "No Response"}}
# Sriram's PISA settings (Dec 11, 2026): agree="low" (1 = strongly agree), SWEED with 2 vectors and
# esub = 1% of the eligible students per country ("SWEED esub = 1% per country"), groups = country.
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


def load_pisa(cycle: int, path: str | None = None, grids: Sequence[str] = ("belonging", "discipline"),
              belonging9: bool | None = None, st87_path: str | None = None) -> pd.DataFrame:
    """Load a PISA student extract (the techsoc v9 parquet files; reading parquet
    needs pyarrow, a loader dependency only). Items are recoded 1..4 in
    questionnaire order (1 = strongly agree / every lesson) and all PISA missing
    codes are NaN. Adds 'grid_administered' (False for 2012 Forms A and UH,
    which did not carry the belonging grid ST87). EFFORT1 / EFFORT2 (2012 and
    2018) are cleaned to 1..10.

    2012 only: belonging9 adds happy, ideal, satisfied (ST87Q07-Q09) from the
    derived file r2-pisa2012-st87q01-09.parquet (made by r2_extract_2012_st87.py from the raw
    R-format student file). None = add them if that file exists, True = require it, False = skip.
    The derived file's ST87Q01-Q06 are checked against the extract.

    Example:
        >>> d = load_pisa(2012)  # doctest: +SKIP
        >>> screen_pisa(d, grid="belonging9")  # doctest: +SKIP
    """
    d = pd.read_parquet(path or PISA_EXTRACT.format(cycle=cycle))
    cols = [c for g in grids for c in (BELONGING if g == "belonging" else DISCIPLINE)]
    for c in cols:
        d[c] = clean_pisa_codes(d[c])
    for c in ("EFFORT1", "EFFORT2"):
        if c in d.columns:
            d[c] = clean_effort(d[c])
    if cycle == 2012:
        d["grid_administered"] = d["FORM"].isin(["StQ Form B", "StQ Form C"])
        if belonging9 is None:
            belonging9 = bool(st87_path or PISA_2012_ST87) and os.path.exists(st87_path or PISA_2012_ST87)
        if belonging9:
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
    d.attrs = {"cycle": cycle, "pisa_codes": PISA_CODES.get(cycle, {}), "missing_codes": PISA_MISSING.get(cycle, {}),
               "scale": [1, 4], "agree": "low", "belonging_key": BELONGING_KEY}
    return d


def screen_pisa(d: pd.DataFrame, grid: str = "belonging6", flag_mode: str = DEFAULT_FLAG_MODE,
                administered_only: bool = True, **kw) -> pd.DataFrame:
    """screen() with Sriram's PISA settings (PISA_DEFAULTS) in one call.

    grid = "belonging6" (the six items common to 2012, 2015, 2018) or "belonging9"
    (2012 only: adds happy, ideal, satisfied). administered_only drops the rows
    whose belonging grid was not administered (2012 Forms A and UH). The effort flag
    is included when d has EFFORT1/EFFORT2 (2012, 2018). Keywords override defaults.

    Example:
        >>> res = screen_pisa(load_pisa(2018), flag_mode="ier")  # doctest: +SKIP
        >>> res.filter(like="_flag").sum()                        # doctest: +SKIP
    """
    items, key = (BELONGING, BELONGING_KEY) if grid == "belonging6" else (BELONGING9, BELONGING9_KEY)
    if grid not in ("belonging6", "belonging9"):
        raise ValueError("grid must be 'belonging6' or 'belonging9'")
    missing = [c for c in items if c not in d.columns]
    if missing:
        raise ValueError(f"columns {missing} not in d (grid 'belonging9' exists for PISA 2012 only)")
    if administered_only and "grid_administered" in d.columns:
        d = d[d["grid_administered"]]
    args = {**PISA_DEFAULTS, **kw}
    return screen(d, items, key=dict(key), scale=(1, 4), flag_mode=flag_mode, **args)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _read_any(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".json"):
        return pd.read_json(path)
    return pd.read_csv(path)


def _parse_key(s: str | None, items):
    if not s:
        return None
    try:
        return read_key(s)
    except OSError:
        return [int(t) for t in s.replace(",", " ").split()]


def main(argv=None):
    p = argparse.ArgumentParser(prog="exorcise", description="exorcise (CutScale): Sriram's ITEMANAL ports + added careless-responding detectors")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("methods", help="print the method registry as JSON")
    for name in ("screen", "items-report"):
        s = sub.add_parser(name)
        s.add_argument("--data", required=True, help="CSV, parquet or JSON file")
        s.add_argument("--items", required=True, help="comma-separated item columns, grid order")
        s.add_argument("--key", help="key file (NFA.KEY style) or '1,0,1,...'")
        s.add_argument("--scale", default="1,4", help="min,max")
        s.add_argument("--out", help="output .csv or .json (default: stdout JSON)")
        s.add_argument("--id", default="id", help="ID column kept as the row index (default 'id' if present)")
        if name == "screen":
            s.add_argument("--methods", default="all")
            s.add_argument("--group")
            s.add_argument("--agree", default="high", choices=["high", "low"])
            s.add_argument("--flag-mode", default=DEFAULT_FLAG_MODE, choices=["ier", "cutscale"])
            s.add_argument("--cutoff", action="append", default=[], help="name=value, e.g. mahal_alpha=0.01")
            s.add_argument("--flag-full-grid-identical", action="store_true",
                           help="ier mode: also flag full-grid identical answers in longstring_flag and irv_flag")
    a = p.parse_args(argv)
    if a.cmd == "methods":
        print(json.dumps(methods(), indent=1))
        return 0
    df = _read_any(a.data)
    if a.id in df.columns:
        df = df.set_index(a.id)
    items = [t.strip() for t in a.items.split(",")]
    key = _parse_key(a.key, items)
    scale = tuple(int(t) for t in a.scale.split(","))
    if a.cmd == "screen":
        cut = {}
        for kv in a.cutoff:
            n, v = kv.split("=", 1)
            cut[n] = json.loads(v) if v[:1] in "[{" or v.replace(".", "", 1).lstrip("-").isdigit() else v
        ms = "all" if a.methods == "all" else a.methods.split(",")
        res = screen(df, items, key=key, scale=scale, methods=ms, group=a.group, agree=a.agree, flag_mode=a.flag_mode,
                                        flag_full_grid_identical=a.flag_full_grid_identical, **cut)
        if a.out and a.out.endswith(".csv"):
            res.to_csv(a.out)
        else:
            txt = json.dumps(to_jsonable(res))
            open(a.out, "w").write(txt) if a.out else print(txt)
    else:
        rep = items_report(df, items, key=key, scale=scale)
        txt = json.dumps(rep, indent=1)
        open(a.out, "w").write(txt) if a.out else print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
