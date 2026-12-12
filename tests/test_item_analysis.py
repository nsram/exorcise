"""Modern tables, replication paths and undefined estimates."""

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

import exorcise as ex


def test_nfa_item_analysis_and_optional_information():
    raw = ex.datasets.load_nfa()
    original = raw.copy()
    key = raw.attrs["key"]
    reverse = [name for name, v in zip(raw, key, strict=True) if v == 0]
    grid = ex.Grid(list(raw), (1, 9), reverse)
    report = ex.analyze_items(raw, grid=grid)
    assert report.alpha == pytest.approx(0.7843555783371254)
    assert report.items.loc["I8", "item_rest_r"] == pytest.approx(0.03924543709668)
    assert report.n_complete == 150 and report.beta is None
    explicit = ex.analyze_items(raw, grid=grid, include_beta=True)
    assert explicit.beta["beta"] == pytest.approx(0.8148639542425357)
    assert "information" not in explicit.beta
    pd.testing.assert_frame_equal(original, raw)


def test_information_base_cases():
    data = pd.DataFrame(list(product([1, 2], repeat=2)), columns=["a", "b"])
    result = ex.information_beta(data)
    assert result["beta"] == pytest.approx(0, abs=1e-14)
    np.testing.assert_allclose(result["information"], np.eye(2) * np.log(2), atol=1e-6)
    data["b"] = 3 - data.a
    assert ex.information_beta(data)["beta"] == pytest.approx(1)
    assert ex.information_beta(data, return_information=False)["beta"] == pytest.approx(1)
    data["a"] = 1
    assert ex.information_beta(data)["beta"] == pytest.approx(0)
    data["b"] = 2
    assert np.isnan(ex.information_beta(data)["beta"])
    assert "reason" in ex.information_beta(data, ["a"])


def test_information_integer_validation_and_no_matrix():
    d = pd.DataFrame({"a": [1, 2.5], "b": [3, 4]})
    with pytest.raises(ValueError, match="integer"):
        ex.information_beta(d)
    d["a"] = [1, 2]
    assert "beta_experimental" not in ex.items_report(d, list(d))
    assert "beta_experimental" not in ex.items_report(d, list(d), include_beta=False)
    assert "information" in ex.items_report(d, list(d), include_beta=True)["beta_experimental"]
    assert (
        "information"
        not in ex.items_report(d, list(d), include_beta=True, return_information=False)[
            "beta_experimental"
        ]
    )


def test_no_complete_rows_keeps_useful_sections():
    d = pd.DataFrame(
        [
            [1, 1, None, None],
            [2, None, 2, None],
            [None, 3, None, 3],
            [None, None, 4, 4],
            [1, None, 2, None],
            [None, 1, None, 2],
        ],
        columns=list("abcd"),
    )
    report = ex.items_report(d, list(d), include_beta=True)
    assert "exceeds" in report["alpha"]["error"]
    assert report["beta_experimental"]["beta"] is None
    assert report["beta_experimental"]["n_used"] == 0
    assert len(report["itotal"]["rows"]) == 4
    json.dumps(report, allow_nan=False)


def test_subject_selection_and_rekeying():
    d = ex.datasets.load_nfa()
    with pytest.raises(ValueError, match="scale"):
        ex.items_report(d, list(d), key=d.attrs["key"])
    r = ex.items_report(
        d, list(d), key=d.attrs["key"], scale=(1, 9), subjects=[1, 2, 3, 4, 5], include_beta=True
    )
    assert r["n_rows"] == r["alpha"]["n_subjects"] == r["beta_experimental"]["n_used"] == 5
    assert r["itotal"]["summary"]["n_subjects"] == r["stotal_summary"]["n_subjects"] == 5


def test_alpha_sparse_and_constant():
    d = pd.DataFrame(
        [[1, 1, None, None], [2, 2, None, None], [3, 3, None, None], [None, None, 1, 1]]
    )
    assert ex.cronbach_alpha(d)["n_subjects"] == 3
    with pytest.raises(ValueError, match="constant totals"):
        ex.cronbach_alpha(pd.DataFrame([[1, 4], [2, 3], [3, 2]]))
    with pytest.raises(ValueError, match="1-based"):
        ex.respondent_totals(d, select=[0])


def test_id_alignment():
    raw = ex.datasets.load_nfa()
    key = raw.attrs["key"]
    d = ex.reverse_score(raw, key, (1, 9))
    r = ex.respondent_profiles(d, list(d), key, (1, 9))
    masked = ex.mask_respondents(d, list(d), r.iloc[::-1])
    assert masked.index[masked.isna().all(axis=1)].tolist() == ["025", "130", "138", "142", "146"]
    with pytest.raises(ValueError, match="ID"):
        ex.mask_respondents(d, list(d), r.iloc[1:])
    with pytest.raises(ValueError, match="ID"):
        ex.mask_respondents(d, list(d), r.rename(index={"001": "002"}))


def test_fixed_io_decimal_fields_and_overflow(tmp_path):
    d = pd.DataFrame({"a": [2.5, np.nan]}, index=pd.Index(["01", "02"], name="id"))
    text = ex.write_fixed(d, ["a"], id_width=2, item_width=5, decimals=2)
    f = tmp_path / "data.txt"
    f.write_bytes(text.encode("latin-1"))
    got = ex.read_fixed(f, 1, 3, 5, id_width=2, item_names=["a"], decimal_fields=True)
    pd.testing.assert_frame_equal(got, d)
    with pytest.raises(ValueError, match="overflow"):
        ex.write_fixed(d, ["a"], id_width=1)
