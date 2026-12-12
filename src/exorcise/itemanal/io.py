"""Fixed-width and ASCII formats used by ITEMANAL."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .._validation import _as_float_matrix


def read_fixed(
    path: str,
    n_items: int,
    item_start: int,
    item_width: int = 1,
    id_start: int = 1,
    id_width: int = 0,
    item_names: Sequence[str] | None = None,
    strip_id: bool = True,
    *,
    decimal_fields: bool = False,
) -> pd.DataFrame:
    """Read an ITEMANAL fixed-format file (the reader shared by rekey, alpha,
    sweed, iweed, stotal, itotal). Columns are 1-based as in the Pascal prompts.

    Rules (from the .pas readata procedures): one subject per line; trailing
    spaces are trimmed; a line shorter than item_width*n_items+item_start-1 is
    skipped; spaces inside an item field are ignored; a field containing '.'
    is missing (NaN). Pass decimal_fields=True for decimal numbers and a
    single dot as the missing marker. With id_width=0 IDs count accepted rows.

    Example:
        >>> nfa = read_fixed("NFA.DTA", n_items=31, item_start=5, id_start=1, id_width=4)  # doctest: +SKIP
    """
    if min(n_items, item_start, item_width, id_start) < 1 or id_width < 0:
        raise ValueError("Fixed-width positions and item widths must be positive")
    names = list(item_names) if item_names else [f"I{j + 1}" for j in range(n_items)]
    minlength = item_width * n_items + item_start - 1
    ids, rows = [], []
    with open(path, "rb") as fh:
        text = fh.read().decode("latin-1")
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.rstrip(" ")
        if len(line) < minlength:
            continue
        sid = line[id_start - 1 : id_start - 1 + id_width] if id_width > 0 else str(len(rows) + 1)
        vals = []
        for j in range(n_items):
            a = item_start - 1 + j * item_width
            st = line[a : a + item_width].replace(" ", "")
            if st in ("", ".") or ("." in st and not decimal_fields):
                vals.append(np.nan)
            else:
                vals.append(float(st) if decimal_fields else float(int(st)))
        ids.append(sid.strip() if strip_id else sid)
        rows.append(vals)
    df = pd.DataFrame(rows, columns=names, index=pd.Index(ids, name="id"))
    return df


def write_fixed(
    df: pd.DataFrame,
    items: Sequence[str],
    id_width: int = 0,
    item_width: int = 1,
    decimals: int = 0,
) -> str:
    """Write rows the way rekey/sweed/iweed write their output files:
    ID right-justified in id_width, each item right-justified in item_width,
    '.' for missing. decimals=3 mimics the newer iweed (data:wideitem:3)."""
    if id_width < 0 or item_width < 1 or decimals < 0:
        raise ValueError("Invalid field width or decimals")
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
        if len(s) != id_width + len(row) * item_width:
            raise ValueError(f"Fixed-width overflow at ID {sid!r}. Increase the field width.")
        out.append(s)
    return "\r\n".join(out) + "\r\n"


def read_key(path: str) -> list[int]:
    """Read a key file like NFA.KEY: 1 = positively keyed, 0 = negatively keyed,
    separated by spaces. rekey reads to end of the first line (seekeoln)."""
    with open(path, "rb") as fh:
        first = fh.readline().decode("latin-1").replace("\x1a", "")
    if not first.split() or set(first.split()) - {"0", "1"}:
        raise ValueError("A key file must start with space-separated 0 and 1 values")
    return [int(t) for t in first.split()]


def read_set(path: str) -> list[int]:
    """Read an item or subject list like NFA1.SET / NFA2.SET (1-based numbers,
    spaces, one or more lines). Duplicates are kept, as the Pascal does."""
    with open(path, "rb") as fh:
        txt = fh.read().decode("latin-1").replace("\x1a", " ")
    return [int(t) for t in txt.split()]


def format_ascii(
    text: str,
    nvar_in: int,
    nvar_out: int,
    field_out: int,
    ndec: int = 0,
    skip_lines: int = 0,
    skip_cols: int = 0,
    packed: bool = False,
    field_in: int = 0,
    seekeof_quirk: bool = False,
) -> str:
    r"""Reformat ASCII data into fixed-width rectangular records.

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
    are counted (an interpretation of Turbo Pascal SeekEof; not tested in DOS).

    Example:
        >>> format_ascii("1.27 2 3\n4 5 6\n", nvar_in=3, nvar_out=3, field_out=2)
        ' 1 2 3 \n 4 5 6 \n\n'
    """
    if min(nvar_in, nvar_out, field_out) < 1 or (packed and field_in < 1):
        raise ValueError("Positive field widths and variable counts required")
    cs = set(chr(c) for c in range(ord("!"), ord("+") + 1)) | set(
        chr(c) for c in range(ord("-"), ord("~") + 1)
    )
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
            continue  # seekeof skips blank lines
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
            for ch in line[start[v] - 1 : finish.get(v, start[v])]:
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
