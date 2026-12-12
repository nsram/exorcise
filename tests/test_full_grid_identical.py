"""Tests for the optional flag_full_grid_identical."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd

import exorcise as ex
from exorcise import datasets

ITEMS = list("abcdef")


def planted():
    """40 varied rows plus 10 full-grid identical rows (all 2s), so the exclusive P95 / P5
    percentiles land on the identical-answer value and ier mode flags none of them."""
    rng = np.random.default_rng(20261211)
    rows = []
    while len(rows) < 40:
        r = rng.integers(1, 5, 6)
        if len(set(r)) > 1:
            rows.append(r)
    rows += [np.array([2, 2, 2, 2, 2, 2])] * 10
    return pd.DataFrame(rows, columns=ITEMS)


def identical(d):
    X = d[ITEMS].to_numpy(float)
    return (~np.isnan(X)).all(1) & (np.nanmin(X, 1) == np.nanmax(X, 1))


def test_default_is_off_and_ier_misses_identical_rows():
    d = planted()
    res = ex.screen(d, ITEMS, scale=(1, 4), methods=["longstring", "irv"])
    assert res.attrs["flag_mode"] == "ier"
    assert res.attrs["flag_full_grid_identical"] is False
    m = identical(d)
    assert m.sum() == 10
    assert not res.loc[m, "longstring_flag"].any()
    assert not res.loc[m, "irv_flag"].any()


def test_option_flags_identical_rows_in_ier_mode():
    d = planted()
    base = ex.screen(d, ITEMS, scale=(1, 4), methods=["longstring", "irv"])
    res = ex.screen(
        d, ITEMS, scale=(1, 4), methods=["longstring", "irv"], flag_full_grid_identical=True
    )
    m = identical(d)
    assert res.loc[m, "longstring_flag"].all() and res.loc[m, "irv_flag"].all()
    for c in ("longstring_flag", "irv_flag"):
        assert np.array_equal(res.loc[~m, c], base.loc[~m, c])
    assert list(res.columns) == list(base.columns)  # no new column, no combined score
    assert res.attrs["flag_full_grid_identical"] is True


def test_partial_rows_with_missing_are_not_full_grid_identical():
    d = planted()
    d.loc[0, ITEMS] = [3, 3, np.nan, 3, 3, 3]
    res = ex.screen(
        d, ITEMS, scale=(1, 4), methods=["longstring", "irv"], flag_full_grid_identical=True
    )
    base = ex.screen(d, ITEMS, scale=(1, 4), methods=["longstring", "irv"])
    assert res.loc[0, "longstring_flag"] == base.loc[0, "longstring_flag"]
    assert res.loc[0, "irv_flag"] == base.loc[0, "irv_flag"]


def test_option_changes_nothing_in_fixed_mode():
    d = planted()
    a = ex.screen(d, ITEMS, scale=(1, 4), methods=["longstring", "irv"], flag_mode="fixed")
    b = ex.screen(
        d,
        ITEMS,
        scale=(1, 4),
        methods=["longstring", "irv"],
        flag_mode="fixed",
        flag_full_grid_identical=True,
    )
    pd.testing.assert_frame_equal(a, b)
    assert a.loc[identical(d), "longstring_flag"].all()


def test_option_on_pisa_demo_and_screen_pisa():
    d = datasets.load_demo("pisa2018")
    items = d.attrs["items"]
    X = d[items].to_numpy(float)
    full = (~np.isnan(X)).all(1) & (X == X[:, [0]]).all(1)
    assert full.sum() > 0
    base = ex.screen_pisa(d)
    res = ex.screen_pisa(d, flag_full_grid_identical=True)
    for c in ("longstring_flag", "irv_flag"):
        assert res.loc[full, c].all()
        assert np.array_equal(res.loc[~full, c], base.loc[~full, c])
    for c in [
        c for c in base.columns if c.endswith("_flag") and c not in ("longstring_flag", "irv_flag")
    ]:
        assert np.array_equal(res[c], base[c])


def test_methods_registry_lists_option():
    assert "flag_full_grid_identical" in [m["name"] for m in ex.methods()]


def test_cli_option(tmp_path):
    d = planted()
    p = tmp_path / "a.csv"
    d.to_csv(p, index=False)
    args = [
        sys.executable,
        "-m",
        "exorcise",
        "screen",
        "--data",
        str(p),
        "--items",
        ",".join(ITEMS),
        "--methods",
        "longstring,irv",
    ]
    off = pd.DataFrame(
        json.loads(subprocess.run(args, capture_output=True, text=True, check=True).stdout)["rows"]
    )
    on = pd.DataFrame(
        json.loads(
            subprocess.run(
                args + ["--flag-full-grid-identical"], capture_output=True, text=True, check=True
            ).stdout
        )["rows"]
    )
    m = identical(d)
    assert not off.loc[m, "longstring_flag"].astype(bool).any()
    assert (
        on.loc[m, "longstring_flag"].astype(bool).all() and on.loc[m, "irv_flag"].astype(bool).all()
    )
