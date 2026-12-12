"""Parity of the added detectors with the ier package (insufficient-effort).
Skipped when ier is not installed."""

import numpy as np
import pytest

ier = pytest.importorskip("ier")

import exorcise as ex  # noqa: E402
from exorcise import datasets  # noqa: E402

CASES = ["nfa", "pisa2015", "pisa2018"]


def close(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(a)
    assert np.allclose(a[m], b[m], atol=tol, rtol=0)


@pytest.mark.parametrize("name", CASES)
def test_parity(name):
    d = datasets.load_demo(name)
    items, key, (lo, hi) = d.attrs["items"], d.attrs["key"], d.attrs["scale"]
    agree_low = d.attrs["agree"] == "low"
    X = d[items].to_numpy(float)
    res = ex.screen(
        d,
        items,
        key=key,
        scale=(lo, hi),
        agree=d.attrs["agree"],
        methods=["longstring", "irv", "psychant", "acquiescence", "extreme", "mahalanobis"],
    )
    s, f = ier.longstring_flag(X)
    close(res.longstring, s)
    assert np.array_equal(res.longstring_flag, f)
    s, f = ier.irv_flag(X)
    close(res.irv, s)
    assert np.array_equal(res.irv_flag, f)
    s, f = ier.psychant_flag(X, critval=-0.60)
    close(res.psychant, s)
    assert np.array_equal(res.psychant_flag, f)
    kv = [key[c] for c in items] if isinstance(key, dict) else list(key)
    P = [i for i, v in enumerate(kv) if v == 1]
    N = [i for i, v in enumerate(kv) if v == 0]
    m = min(len(P), len(N))
    Xa = (lo + hi - X) if agree_low else X
    s, f = ier.acquiescence_flag(
        Xa, scale_min=lo, scale_max=hi, positive_items=P[:m], negative_items=N[:m]
    )
    close(res.acquiescence, s)
    assert np.array_equal(res.acquiescence_flag, f)
    u3 = ier.u3_poly(X, scale_min=lo, scale_max=hi)
    close(res.extreme_share, u3)
    assert np.array_equal(res.extreme_avoid_flag, u3 < np.nanpercentile(u3, 5.0))
    close(res.midpoint_share, ier.midpoint_responding(X, scale_min=lo, scale_max=hi))
    dd, f = ier.mahad(X, flag=True, confidence=0.95, na_rm=True)
    close(res.mahal_d, dd, 1e-8)
    assert np.array_equal(res.mahal_flag, f)


def test_sweed_nsel1_equals_abs_person_total_on_nfa():
    d = datasets.load_demo("nfa")
    sw = ex.screen(
        d,
        d.attrs["items"],
        key=d.attrs["key"],
        scale=(1, 9),
        methods=["sweed"],
        sweed_nsel=1,
        sweed_esub=0,
    )
    pt = np.abs(ier.person_total(d[d.attrs["items"]].to_numpy(float)))
    assert np.max(np.abs(sw.sweed_index.to_numpy() - pt)) < 1e-9


def test_nonempty_antonym_pairs():
    """The bundled demos alone have no finite default antonym scores."""
    rng = np.random.default_rng(1)
    first = rng.integers(1, 5, size=(200, 3))
    other = 5 - first
    other[:15] = rng.integers(1, 5, size=(15, 3))
    x = np.column_stack((first, other))
    import pandas as pd

    d = pd.DataFrame(x, columns=list("abcdef"))
    got = ex.screen(d, list(d), methods="psychant")
    scores, flags = ier.psychant_flag(x)
    assert len(got.attrs["psychant_pairs"]) == 3
    assert np.isfinite(scores).all() and flags.any()
    close(got.psychant, scores)
    assert np.array_equal(got.psychant_flag, flags)
