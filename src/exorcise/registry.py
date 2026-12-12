"""One registry for discovery, defaults, CLI choices and option validation."""

from __future__ import annotations

import inspect
import math
from copy import deepcopy
from numbers import Integral, Real

from . import itemanal
from ._validation import profile_options
from .serialization import to_jsonable

DEFAULT_FLAG_MODE = "ier"
FLAG_MODES = ("ier", "fixed")
_MEASURES = {
    "sweed": {
        "origin": "Sriram",
        "source": "N. Sriram, ITEMANAL (Department of Social Work and Psychology, National University of Singapore, c. 1991-1997): SWEED.PAS (152f381c...), ITEMANAL.DOC",
        "purpose": "Mean absolute correlation with raw group profiles formed from keyed means.",
        "params": {"sweed_nsel": 2, "sweed_esub": 5, "sweed_sort": "auto"},
        "needs_key": True,
        "columns": ["sweed_index", "sweed_rank", "sweed_flag"],
    },
    "longstring": {
        "origin": "added",
        "source": "Johnson (2005) via Meade & Craig (2012), doi:10.1037/a0028085; Curran (2016); ier.longstring_scores",
        "purpose": "Longest run of identical responses in presentation order.",
        "params": {
            "longstring_na_rm": True,
            "longstring_threshold": None,
            "longstring_percentile": 95.0,
        },
        "columns": ["longstring", "longstring_flag"],
    },
    "irv": {
        "origin": "added",
        "source": "Dunn et al. (2018), doi:10.1007/s10869-016-9479-0; ier.irv",
        "purpose": "Within-person population standard deviation on raw answers.",
        "params": {"irv_threshold": None, "irv_percentile": 5.0},
        "columns": ["irv", "irv_flag"],
    },
    "psychant": {
        "origin": "added",
        "source": "Johnson (2005) via Meade & Craig (2012), doi:10.1037/a0028085; Huang et al. (2012); Curran (2016); ier.psychant",
        "purpose": "Within-person correlation across negatively associated item pairs.",
        "params": {
            "psychant_critval": -0.6,
            "item_correlations": "complete",
            "psychant_threshold": None,
            "psychant_percentile": 95.0,
            "psychant_fallback": False,
            "psychant_min_pairs": 3,
            "psychant_max_pairs": 30,
        },
        "columns": ["psychant", "psychant_npairs", "psychant_flag"],
    },
    "acquiescence": {
        "origin": "added",
        "source": "Baumgartner & Steenkamp (2001), doi:10.1509/jmkr.38.2.143.18840; ier.acquiescence",
        "purpose": "Normalized endorsement and joint agreement on opposing items.",
        "params": {
            "agree": "high",
            "acquiescence_pairs": None,
            "acquiescence_threshold": None,
            "acquiescence_percentile": 95.0,
            "acquiescence_rule": "mean",
        },
        "columns": ["acquiescence", "acq_both_share", "acquiescence_flag"],
    },
    "extreme": {
        "origin": "added",
        "source": "Baumgartner & Steenkamp (2001), doi:10.1509/jmkr.38.2.143.18840; ier.u3_poly, ier.midpoint_responding",
        "purpose": "Endpoint and midpoint shares. The optional flag targets low endpoint use.",
        "params": {"extreme_threshold": None, "extreme_percentile": 5.0},
        "columns": ["extreme_share", "midpoint_share", "extreme_avoid_flag"],
    },
    "mahalanobis": {
        "origin": "added",
        "source": "Meade & Craig (2012), doi:10.1037/a0028085; Curran (2016); Niessen et al. (2016); ier.mahad",
        "purpose": "Distance from the complete-case group mean using sample covariance.",
        "params": {"confidence": 0.95},
        "columns": ["mahal_d", "mahal_d2", "mahal_p", "mahal_flag"],
    },
    "effort": {
        "origin": "added",
        "source": "PISA effort thermometer: OECD (2019), PISA 2018 Results I, Annex A8, doi:10.1787/5f07c754-en; OECD (2022), Developing measures of engagement in PISA. Cutoff 1-3 = low effort: ACER Snapshots issue 20 (De Bortoli, 2025). Self-report, not timing.",
        "purpose": "Self-reported test effort (1-10). Flag = EFFORT1 <= 3. The hypothetical-minus-reported gap is a score only.",
        "params": {"effort_cols": ["EFFORT1", "EFFORT2"], "effort_low_max": 3},
        "columns": ["effort_real", "effort_hyp", "effort_gap", "effort_low_flag"],
    },
}

_FIXED = {
    "longstring_threshold": "k",
    "irv_threshold": 0.0,
    "psychant_threshold": 1e-12,
    "psychant_fallback": True,
    "item_correlations": "pairwise",
    "acquiescence_rule": "agree_both_all",
    "extreme_threshold": 0.0,
    "confidence": 0.999,
    "min_answered": "half",
}

_DEFAULTS = {"min_answered": 1}
for _method in _MEASURES.values():
    _DEFAULTS.update(_method["params"])

# Original ITEMANAL name and Pascal source (SHA-256 prefix) for each port.
ORIGINALS = {
    "fascii": ("FASCII", "FASCII program, header 'Program sa' (5715f0de...)"),
    "rekey": ("REKEY", "REKEY.PAS (d94fa278...)"),
    "alpha": ("ALPHA", "ALPHA.PAS (15f48b8f..., older 252545d5...)"),
    "beta": ("BETA (experimental)", "BETA.PAS (b70d08fb...)"),
    "stotal": ("STOTAL", "STOTAL.PAS (3170279f...)"),
    "itotal": ("ITOTAL", "ITOTAL.PAS (2c14b33a...)"),
    "sweed": ("SWEED", "SWEED.PAS (152f381c...)"),
    "iweed": ("IWEED", "IWEED.PAS (e61e9a80..., older 4ee0a7ec...)"),
    "sweed_output": ("SWEED (output step)", "SWEED.PAS (152f381c...)"),
}

PORT_NAMES = {
    "fascii": "format_ascii",
    "rekey": "reverse_score",
    "alpha": "cronbach_alpha",
    "beta": "information_beta",
    "stotal": "respondent_totals",
    "itotal": "item_totals",
    "sweed": "respondent_profiles",
    "iweed": "item_profiles",
    "sweed_output": "mask_respondents",
}


def methods(kind: str | None = None) -> list[dict]:
    """List available methods. Restrict kind to screen, itemanal or info."""
    if kind not in (None, "screen", "itemanal", "info"):
        raise ValueError("kind must be screen, itemanal or info")
    records = [dict(name=n, kind="screen", **spec) for n, spec in _MEASURES.items()]
    for short, name in PORT_NAMES.items():
        func = getattr(itemanal, name)
        params = inspect.signature(func).parameters
        records.append(
            dict(
                name=name if short in _MEASURES else short,
                alias=short,
                function=name,
                kind="itemanal",
                origin="Sriram",
                original=ORIGINALS[short][0],
                source="N. Sriram, ITEMANAL (National University of Singapore): "
                + ORIGINALS[short][1],
                purpose=inspect.getdoc(func).splitlines()[0],
                required=[k for k, v in params.items() if v.default is inspect.Parameter.empty],
                params={
                    k: v.default
                    for k, v in params.items()
                    if v.default is not inspect.Parameter.empty
                },
            )
        )
    records.extend(
        [
            dict(
                name="flag_modes",
                kind="info",
                origin="info",
                params={"ier": _DEFAULTS, "fixed": {**_DEFAULTS, **_FIXED}},
            ),
            dict(
                name="flag_full_grid_identical",
                kind="info",
                origin="info",
                params={"flag_full_grid_identical": False},
                purpose="Also flag complete identical grids for long-string and IRV in ier mode.",
            ),
        ]
    )
    return to_jsonable([r for r in records if kind is None or r["kind"] == kind])


def describe(name: str) -> dict:
    """Look up one screening method or item-analysis function by name."""
    for record in methods():
        if name == record["name"] or name == record.get("function"):
            return record
    raise ValueError(f"Unknown method {name!r}. See methods().")


def _number(name, value, lower=-math.inf, upper=math.inf):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not lower <= value <= upper
    ):
        raise ValueError(f"Invalid {name}: {value!r}")


def resolve_options(methods, flag_mode, overrides, n_items):
    """Resolve defaults once, then validate both CLI and Python arguments."""
    if flag_mode not in FLAG_MODES:
        raise ValueError(f"flag_mode must be one of {FLAG_MODES}")
    if isinstance(methods, str):
        selected = list(_MEASURES) if methods == "all" else [methods]
    else:
        selected = list(methods)
    unknown = set(selected) - _MEASURES.keys()
    if not selected or unknown or len(set(selected)) != len(selected):
        raise ValueError(f"Choose unique method names from {list(_MEASURES)}. Got {selected!r}")
    unknown = overrides.keys() - _DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown options {sorted(unknown)}. See methods() for valid names.")
    options = deepcopy(_DEFAULTS)
    if flag_mode == "fixed":
        options.update(_FIXED)
    options.update(overrides)
    if options["longstring_threshold"] == "k":
        options["longstring_threshold"] = n_items
    if options["min_answered"] == "half":
        options["min_answered"] = (n_items + 1) // 2
    for name, value in options.items():
        if name.endswith("_percentile"):
            _number(name, value, 0, 100)
            other = name.replace("_percentile", "_threshold")
            if name in overrides and options[other] is not None:
                raise ValueError(f"Set {other}=None to use {name}")
        elif name.endswith("_threshold") and value is not None:
            _number(name, value)
    for name in ("longstring_na_rm", "psychant_fallback"):
        if not isinstance(options[name], bool):
            raise ValueError(f"{name} must be boolean")
    for name in ("min_answered", "psychant_min_pairs", "psychant_max_pairs", "effort_low_max"):
        value = options[name]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if options["min_answered"] > n_items:
        raise ValueError("min_answered exceeds grid length")
    if options["psychant_min_pairs"] > options["psychant_max_pairs"]:
        raise ValueError("psychant_min_pairs exceeds psychant_max_pairs")
    _number("confidence", options["confidence"])
    if not 0 < options["confidence"] < 1:
        raise ValueError("confidence must be strictly between 0 and 1")
    _number("effort_low_max", options["effort_low_max"], 1, 10)
    _number("psychant_critval", options["psychant_critval"], -1, 0)
    for name, choices in {
        "agree": ("low", "high"),
        "item_correlations": ("complete", "pairwise"),
        "acquiescence_rule": ("mean", "agree_both_all"),
    }.items():
        if options[name] not in choices:
            raise ValueError(f"{name} must be one of {choices}")
    if options["acquiescence_rule"] == "agree_both_all" and (
        {"acquiescence_threshold", "acquiescence_percentile"} & overrides.keys()
    ):
        raise ValueError("Set acquiescence_rule='mean' to override the mean-based cutoff")
    cols = options["effort_cols"]
    if (
        not isinstance(cols, (list, tuple))
        or len(cols) != 2
        or any(not isinstance(c, str) or not c for c in cols)
        or cols[0] == cols[1]
    ):
        raise ValueError("effort_cols needs two distinct column names")
    profile_options(options["sweed_nsel"], options["sweed_esub"], options["sweed_sort"])
    return selected, options
