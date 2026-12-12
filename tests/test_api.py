import doctest
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import exorcise as ex
from exorcise import core, datasets, pisa
from exorcise.itemanal import io, totals


def test_version_and_default_mode():
    assert ex.__version__ == "0.2.0"
    assert ex.DEFAULT_FLAG_MODE == "ier"


def test_methods_registry():
    names = [m["name"] for m in ex.methods()]
    for n in (
        "sweed",
        "longstring",
        "irv",
        "psychant",
        "acquiescence",
        "extreme",
        "mahalanobis",
        "effort",
        "rekey",
        "alpha",
        "beta",
        "stotal",
        "itotal",
        "iweed",
        "fascii",
    ):
        assert n in names


def test_screen_separate_flags_no_combined_score():
    d = datasets.load_demo("pisa2018")
    res = ex.screen_pisa(d)
    flags = [c for c in res.columns if c.endswith("_flag")]
    assert len(flags) == 8 and all(res[c].dtype == bool for c in flags)
    assert not any(
        w in c for c in res.columns for w in ("combined", "serious", "composite", "total_score")
    )
    assert res.attrs["flag_mode"] == "ier"
    json.dumps(ex.to_jsonable(res))


def test_demo_shapes():
    for nm in ("pisa2015", "pisa2018"):
        d = datasets.load_demo(nm)
        assert len(d) == 3000 and set(d.attrs["items"]) <= set(d.columns)
        x = d[d.attrs["items"]].to_numpy(float)
        assert np.nanmin(x) >= 1 and np.nanmax(x) <= 4
    assert "EFFORT1" in datasets.load_demo("pisa2018").columns


def test_nfa_bundled_and_local_path(monkeypatch):
    monkeypatch.delenv("EXORCISE_NFA_DIR", raising=False)
    assert datasets.list_demos()["nfa"]["bundled"] is True
    d = datasets.load_nfa()
    assert d.shape == (150, 31) and len(d.attrs["key"]) == 31 and sum(d.attrs["key"]) == 15
    assert (
        "Data courtesy of Dr Perry Morrison; coded and entered by Chan Yi Ling; collected and shared by N. Sriram"
        in d.attrs["source"]
    )
    assert datasets.load_demo("nfa").shape == (150, 31)
    local = datasets.load_nfa(datasets.data_path("nfa"))
    pd.testing.assert_frame_equal(d, local)


def test_items_report_and_rekey():
    d = datasets.load_demo("pisa2015")
    rep = ex.items_report(d, d.attrs["items"], key=d.attrs["key"], scale=(1, 4))
    assert 0 < rep["alpha"]["alpha"] < 1
    assert "beta_experimental" not in rep  # off by default
    with_beta = ex.items_report(
        d, d.attrs["items"], key=d.attrs["key"], scale=(1, 4), include_beta=True
    )
    assert with_beta["beta_experimental"]["experimental"] is True


def test_doctests():
    for mod in (core, datasets, ex, pisa, io, totals):
        r = doctest.testmod(mod, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
        assert r.failed == 0


def test_cli_methods():
    out = subprocess.run(
        [sys.executable, "-m", "exorcise", "methods"], capture_output=True, text=True, check=True
    )
    assert "sweed" in out.stdout
