"""Contracts for respondent scoring, summaries and the command line."""

import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import exorcise as ex
from exorcise import core


def test_function_discovery_and_imports():
    assert len({m["name"] for m in ex.methods()}) == len(ex.methods())
    for spec in ex.methods(kind="itemanal"):
        assert getattr(ex, spec["function"]) is getattr(core, spec["alias"])
    assert ex.describe("information_beta")["params"]["return_information"]
    options = ex.describe("irv")
    options["params"]["irv_percentile"] = 100
    assert ex.describe("irv")["params"]["irv_percentile"] == 5
    assert set(ex.describe("flag_modes")["params"]) == {"ier", "fixed"}


def test_basic_assessment():
    df = pd.DataFrame(
        [[5, 5, 5], [1, None, None], [None, None, None]], columns=list("abc"), index=list("XYZ")
    )
    result = ex.assess(df, list(df))
    assert result.rows.full_grid_identical.tolist() == [True, False, False]
    assert result.rows.irv.count() == 1
    assert result.summary().loc["longstring", "scored"] == 2
    assert result.summary().flagged.isna().all()
    assert result.explain("X")["methods"]["longstring"]["value"] == 3
    assert not result.rows.filter(like="_flag").shape[1]
    json.dumps(result.explain("Z"), allow_nan=False)
    with pytest.raises(ValueError, match="flag_mode"):
        ex.assess(df, list(df), irv_threshold=0)


def test_named_grid_and_nullable_decisions():
    df = pd.DataFrame([[4, 4, 4, 4], [1, None, None, None], [1, 2, 3, 4]], columns=list("abcd"))
    g = ex.Grid(list(df), (1, 4), reverse=["b", "d"])
    assert g.key == {"a": 1, "b": 0, "c": 1, "d": 0}
    a = ex.assess(df, grid=g, flag_mode="fixed")
    assert a.rows.irv_flag.iloc[0]
    assert pd.isna(a.rows.irv_flag.iloc[1])
    assert not a.rows.irv_flag.iloc[2]
    assert a.summary().loc["irv", "flagged"] == 1
    assert a.explain(0)["methods"]["irv"]["cutoff"] == 0.0
    json.dumps(ex.to_jsonable(a.rows), allow_nan=False)


@pytest.mark.parametrize(
    "args",
    [
        {"irv_thresold": 1},
        {"key": [1, 0, 1]},
        {"key": [1, 0.5]},
        {"key": {"a": 1}},
        {"group": "missing"},
        {"confidence": 1.2},
        {"scale": (5, 1)},
        {"agree": "left"},
        {"sweed_esub": -1},
        {"sweed_nsel": 0},
        {"longstring_na_rm": "false"},
        {"irv_threshold": 1, "irv_percentile": 2},
        {"effort_cols": ["effort"]},
        {"psychant_min_pairs": 0},
        {"min_answered": 3},
        {"methods": ["irv", "irv"]},
    ],
)
def test_invalid_options(args):
    with pytest.raises(ValueError):
        ex.screen(pd.DataFrame({"a": [1], "b": [2]}), ["a", "b"], **args)


@pytest.mark.parametrize("value", ["malformed", 99, float("inf")])
def test_bad_cell_has_location(value):
    with pytest.raises(ValueError, match="person.*item.*q2"):
        ex.screen(pd.DataFrame({"q1": [2], "q2": [value]}, index=["person"]), ["q1", "q2"])


def test_no_automatic_all_group_flags():
    df = pd.DataFrame(
        [[4, 1, 4, 1], [1, 4, 1, 4], [2, 3, 2, 3], [3, 2, 3, 2]], columns=list("abcd")
    )
    out = ex.screen(df, list(df), key=[1, 0, 1, 0], methods="sweed")
    assert out.sweed_index.notna().all() and not out.sweed_flag.any()
    assert "reason" in out.attrs["sweed_groups"][0]


def test_explicit_pairs_and_missing_group():
    df = pd.DataFrame([[4, 1, 4, 1]], columns=list("abcd"))
    t = ex.screen(
        df,
        list(df),
        key=[1, 1, 0, 0],
        methods="acquiescence",
        flag_mode="fixed",
        acquiescence_pairs=[("a", "c")],
    )
    assert t.acq_both_share.iloc[0] == 1 and t.acquiescence_flag.iloc[0]
    df["g"] = pd.Series([pd.NA], dtype="string")
    with pytest.raises(ValueError, match="group"):
        ex.screen(df, list("abcd"), group="g")


def test_effort_uses_real_column_alone():
    df = pd.DataFrame({"x": [1, 1, 1], "EFFORT1": [1, 5, 99]})
    r = ex.screen(df, ["x"], methods="effort")
    assert r.effort_low_flag.tolist() == [True, False, False]
    assert r.effort_gap.isna().all()


def test_probability_tail_and_quantile():
    assert core.chi2_sf_vec(np.array([401.0]), 450)[0] == pytest.approx(0.95296029403312)
    assert ex.chi2_sf(100, 2) == pytest.approx(math.exp(-50), abs=1e-32)
    assert ex.chi2_sf(ex.chi2_ppf(0.999, 6), 6) == pytest.approx(0.001)


def test_demo_profiles_and_fixed_flags():
    d = ex.datasets.load_demo("pisa2018")
    result = ex.screen_pisa(d)
    summary = ex.summarize(result)
    assert summary.loc["sweed", ["scored", "flagged"]].tolist() == [2595, 79]
    assert summary.loc["psychant", "scored"] == 0
    assert summary.loc["psychant", "reason"]
    assert ex.screen_pisa(d, flag_mode="fixed").extreme_avoid_flag.sum() == 890


def test_cli_ids_booleans_and_validation(tmp_path):
    path = tmp_path / "demo.csv"
    path.write_text("id,a,b,c,d\n001,2,,2,1\n002,1,2,3,4\n")
    cmd = [
        sys.executable,
        "-m",
        "exorcise",
        "screen",
        "--data",
        str(path),
        "--items",
        "a,b,c,d",
        "--methods",
        "longstring",
        "--cutoff",
        "longstring_na_rm=false",
    ]
    payload = json.loads(subprocess.check_output(cmd, text=True))
    assert payload["rows"][0]["id"] == "001"
    assert payload["rows"][0]["longstring"] == 1
    assert payload["attrs"]["params"]["longstring_na_rm"] is False
    bad = subprocess.run(cmd + ["--cutoff", "mahal_alpha=0.01"], capture_output=True, text=True)
    assert bad.returncode == 2 and "Unknown options" in bad.stderr and "Traceback" not in bad.stderr


def test_cli_item_report(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("a,b,c\n1,4,1\n2,3,2\n3,2,3\n")
    cmd = [
        sys.executable,
        "-m",
        "exorcise",
        "items-report",
        "--data",
        str(path),
        "--items",
        "a,b,c",
        "--reverse",
        "b",
    ]
    payload = json.loads(subprocess.check_output(cmd, text=True))
    assert payload["alpha"]["alpha"] == pytest.approx(1)
    assert "beta_experimental" not in payload
    with_beta = json.loads(subprocess.check_output([*cmd, "--beta"], text=True))
    assert with_beta["beta_experimental"]["experimental"] is True
    assert "information" in with_beta["beta_experimental"]
    compact = json.loads(subprocess.check_output([*cmd, "--beta", "--no-matrix"], text=True))
    assert "information" not in compact["beta_experimental"]
