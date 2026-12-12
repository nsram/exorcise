"""Behaviour that 0.2.0 changed on purpose, documented in the CHANGELOG."""

import pytest

import exorcise as ex

OLD_PRESET = "cuts" + "cale"  # the 0.1.0 label, removed without an alias


def test_old_preset_label_is_rejected():
    d = ex.datasets.load_demo("pisa2018")
    with pytest.raises(ValueError, match="flag_mode"):
        ex.screen_pisa(d, flag_mode=OLD_PRESET)
    with pytest.raises(ValueError, match="flag_mode"):
        ex.screen(d, d.attrs["items"], key=d.attrs["key"], flag_mode=OLD_PRESET)
    assert ex.screen_pisa(d, flag_mode="fixed").attrs["flag_mode"] == "fixed"


def test_subjects_filter_every_section_of_items_report():
    nfa = ex.datasets.load_nfa()
    items, key = nfa.attrs["items"], nfa.attrs["key"]
    full = ex.items_report(nfa, items, key=key, scale=(1, 9))
    subset = ex.items_report(nfa, items, key=key, scale=(1, 9), subjects=list(range(1, 50)))
    assert round(full["alpha"]["alpha"], 4) == 0.7844
    assert round(subset["alpha"]["alpha"], 4) == 0.6889
    assert subset["alpha"]["n_subjects"] == subset["itotal"]["summary"]["n_subjects"] == 49


def test_items_report_leaves_beta_out_by_default():
    nfa = ex.datasets.load_nfa()
    items, key = nfa.attrs["items"], nfa.attrs["key"]
    assert "beta_experimental" not in ex.items_report(nfa, items, key=key, scale=(1, 9))
    r = ex.items_report(nfa, items, key=key, scale=(1, 9), include_beta=True)
    assert round(r["beta_experimental"]["beta"], 6) == 0.814864


def test_registry_lists_original_itemanal_names():
    records = {m["alias"]: m for m in ex.methods(kind="itemanal")}
    originals = {
        "fascii": "FASCII",
        "rekey": "REKEY",
        "alpha": "ALPHA",
        "beta": "BETA (experimental)",
        "stotal": "STOTAL",
        "itotal": "ITOTAL",
        "sweed": "SWEED",
        "iweed": "IWEED",
    }
    for alias, name in originals.items():
        assert records[alias]["original"] == name
        assert "N. Sriram" in records[alias]["source"]
        assert ".PAS" in records[alias]["source"] or alias == "fascii"
    assert "SWEED.PAS" in records["sweed"]["source"]


def test_sweed_guard_flags_nobody_when_review_count_selects_everyone():
    d = ex.datasets.load_demo("pisa2015")
    small = d[d.CNT == "QUD"]  # five students with a complete grid in the demo
    res = ex.screen(
        small, d.attrs["items"], key=d.attrs["key"], scale=(1, 4), methods="sweed", sweed_esub=5
    )
    assert int(res.sweed_flag.sum()) == 0
    detail = res.attrs["sweed_groups"][0]
    assert detail["eligible"] == 5 and "every eligible" in detail["reason"]
