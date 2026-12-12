"""Byte-for-byte regressions against N. Sriram's shipped NFA outputs."""

import os

import numpy as np
import pytest

import exorcise as ex
from exorcise import datasets

NFA_DIR = os.environ.get("EXORCISE_NFA_DIR") or datasets.data_path("nfa")  # bundled copy by default
pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(NFA_DIR, "NFA.DTA")), reason="NFA files not found"
)
P = lambda f: os.path.join(NFA_DIR, f)  # noqa: E731


def raw(f):
    return open(P(f), "rb").read().decode("latin-1")


def f_(x, w, d):
    return f"{x:{w}.{d}f}"


def render_stotal(st, stin, idw):
    a = st.attrs
    L = [
        "",
        f"Input File = {stin}",
        "",
        f"Number of items considered = {a['n_items']}",
        f"Number of subjects  = {a['n_subjects']}",
        "Selected  Items = ",
    ]
    line = ""
    for i, s in enumerate(a["selected_items"], 1):
        line += f"{s:4d}"
        if i % 19 == 0:
            L.append(line)
            line = ""
    L += [line, ""]
    L += [
        f"Grand Subject Total Mean  = {f_(a['grand_total_mean'], 9, 3)}",
        f"Grand Subject Mean        = {f_(a['grand_subject_mean'], 8, 4)}",
        "",
        "Variance of Subject Total = ".rjust(25) + f_(a["var_subject_total"], 12, 3),
        "Variance of Subject Mean = ".rjust(25) + f_(a["var_subject_mean"], 12, 4),
        "",
        "",
        "Subject Index".rjust(15)
        + "Subject Total".rjust(20)
        + "Subject Mean".rjust(20)
        + "Subject Variance".rjust(20),
        "",
    ]
    for sid, r in st.iterrows():
        L.append(
            str(sid)[:idw].rjust(12)
            + " " * 6
            + f_(r.subject_total, 15, 3)
            + " " * 5
            + f_(r.subject_mean, 15, 4)
            + f_(r.subject_variance, 18, 4)
        )
    return "\n".join(L)


def render_itotal(it, stin):
    a = it.attrs
    L = [
        "",
        f"Input File = {stin}",
        "",
        f"Number of items considered = {a['n_items']}",
        f"Number of subjects  = {a['n_subjects']}",
        "",
        "Selected  Subjects = ",
    ]
    line = ""
    for i, s in enumerate(a["selected_subjects"], 1):
        line += f"{int(s):4d}"
        if i % 19 == 0:
            L.append(line)
            line = ""
    L += [line, ""]
    L += [
        f"Grand Item Total Mean  = {f_(a['grand_item_total_mean'], 9, 3)}",
        f"Grand Item Mean        = {f_(a['grand_item_mean'], 8, 4)}",
        "",
        "Variance of Item Total = ".rjust(25) + f_(a["var_item_total"], 12, 3),
        "Variance of Item Mean  = ".rjust(25) + f_(a["var_item_mean"], 12, 4),
        "",
        "",
        "Item Index".rjust(15)
        + "Item Total".rjust(20)
        + "Item Mean".rjust(20)
        + "Item Variance".rjust(20),
        "",
    ]
    for idx, r in it.iterrows():
        L.append(
            f"{idx:12d}"
            + " " * 6
            + f_(r.item_total, 15, 3)
            + " " * 5
            + f_(r.item_mean, 15, 4)
            + f_(r.item_variance, 18, 4)
        )
    return "\n".join(L)


def same_text(ours, name):
    ref = raw(name).replace("\r\n", "\n").rstrip("\n\x1a ").split("\n")
    mine = ours.rstrip("\n").split("\n")
    return len(mine) == len(ref) and all(a.rstrip() == b.rstrip() for a, b in zip(mine, ref))


@pytest.fixture(scope="module")
def nfa():
    key = ex.read_key(P("NFA.KEY"))
    dta = ex.read_fixed(
        P("NFA.DTA"), 31, item_start=5, item_width=1, id_start=1, id_width=4, strip_id=False
    )
    return key, dta, list(dta.columns)


def test_item_counts(nfa):
    key, dta, items = nfa
    assert dta.shape == (150, 31) and len(key) == 31
    assert sum(key) == 15  # NAff items keyed 1, as listed in NFA.RAW


def test_rekey_byte_identical(nfa):
    key, dta, items = nfa
    assert ex.write_fixed(ex.rekey(dta, key, (1, 9), items), items, 4, 1) == raw("NFA.DAT")


@pytest.mark.parametrize("sort", ["pascal", "stable"])
def test_sweed_byte_identical(nfa, sort):
    key, dta, items = nfa
    dat = ex.read_fixed(P("NFA.DAT"), 31, 5, 1, 1, 4, strip_id=False)
    sw = ex.sweed(dat, items, key, (1, 9), nsel=2, esub=5, sort=sort)
    assert sorted(s.strip() for s in sw.index[sw.sweed_weeded]) == [
        "025",
        "130",
        "138",
        "142",
        "146",
    ]
    assert ex.write_fixed(ex.sweed_output(dat, items, sw), items, 4, 1) == raw("NFASWE.DAT")


def test_iweed_byte_identical(nfa):
    key, dta, items = nfa
    swe = ex.read_fixed(P("NFASWE.DAT"), 31, 5, 1, 1, 4, strip_id=False)
    iw = ex.iweed(swe, items, nsel=1, esub=2)
    assert list(iw.item_index[iw.iweed_weeded]) == [1, 8]
    out = swe.copy()
    out.loc[:, list(iw.index[iw.iweed_weeded | iw.iweed_excluded])] = np.nan
    assert ex.write_fixed(out, items, 4, 1) == raw("NFAIWE.DAT")
    assert out.notna().any().sum() == 29  # 31 items minus the 2 weeded


def test_stotal_text_identical(nfa):
    key, dta, items = nfa
    swe = ex.read_fixed(P("NFASWE.DAT"), 31, 5, 1, 1, 4, strip_id=False)
    st = ex.stotal(swe, items, select=ex.read_set(P("NFA1.SET")))
    assert same_text(render_stotal(st, "nfaswe.dat", 4), "NFASWE.ST")


def test_itotal_text_identical(nfa):
    key, dta, items = nfa
    iwe = ex.read_fixed(P("NFAIWE.DAT"), 31, 5, 1, 1, 3, strip_id=True)
    it = ex.itotal(iwe, items, subjects=ex.read_set(P("NFA2.SET")))
    assert same_text(render_itotal(it, "nfaiwe.dat"), "NFAIWE.IT")


def test_alpha_values(nfa):
    key, dta, items = nfa
    dat = ex.read_fixed(P("NFA.DAT"), 31, 5, 1, 1, 4, strip_id=False)
    assert round(ex.alpha(dat, items)["alpha"], 4) == 0.7844
    assert round(ex.alpha(dta, items)["alpha"], 4) == 0.4144


def test_no_item_miskeyed(nfa):
    key, dta, items = nfa
    R = ex.rekey(dta, key, (1, 9), items)[items].to_numpy(float)
    tot = R.sum(1)
    r = np.array([np.corrcoef(R[:, j], tot - R[:, j])[0, 1] for j in range(31)])
    assert (r > 0).all() and int(np.argmin(r)) == 7 and round(float(r.min()), 3) == 0.039


def test_fascii_round_trip(nfa):
    key, dta, items = nfa
    packed = ex.fascii(
        raw("NFA.DAT"), nvar_in=31, nvar_out=31, field_out=2, skip_cols=4, packed=True, field_in=1
    )
    back = np.array(
        [[float(t) for t in line.split()] for line in packed.split("\n") if line.strip()]
    )
    dat = ex.read_fixed(P("NFA.DAT"), 31, 5, 1, 1, 4)
    assert back.shape == (150, 31) and np.array_equal(back, dat.to_numpy(float))
