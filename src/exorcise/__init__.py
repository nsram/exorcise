"""exorcise - careless / insufficient-effort response screening.

Part A ports N. Sriram's ITEMANAL utilities (Department of Social Work and Psychology,
National University of Singapore): FASCII, REKEY, ALPHA, BETA (experimental), STOTAL,
ITOTAL, SWEED, IWEED. Part B adds standard detectors (added by CutScale, not Sriram's):
long-string, IRV, psychometric antonyms, acquiescence, extreme-end avoidance,
Mahalanobis distance, and the PISA effort-thermometer flag.

Every detector writes its own score and its own flag. There is no combined score.

Quick start:
    >>> import exorcise as ex
    >>> d = ex.datasets.load_demo("pisa2018")
    >>> res = ex.screen(d, d.attrs["items"], key=d.attrs["key"], scale=(1, 4), agree="low", group="CNT")
    >>> sorted(c for c in res.columns if c.endswith("_flag"))[:3]
    ['acquiescence_flag', 'effort_low_flag', 'extreme_avoid_flag']
"""
from .core import (  # noqa: F401
    __version__, DEFAULT_FLAG_MODE, PISA_DEFAULTS, BELONGING, BELONGING_KEY, BELONGING9, BELONGING9_KEY,
    DISCIPLINE, PISA_CODES, PISA_MISSING,
    screen, screen_pisa, items_report, rekey, methods, to_jsonable,
    alpha, beta, stotal, itotal, sweed, sweed_output, iweed, fascii,
    read_fixed, write_fixed, read_key, read_set,
    load_pisa, clean_pisa_codes, clean_effort, chi2_sf, chi2_ppf, main,
)
from . import datasets  # noqa: F401

__all__ = [
    "screen", "screen_pisa", "items_report", "rekey", "methods", "to_jsonable",
    "alpha", "beta", "stotal", "itotal", "sweed", "sweed_output", "iweed", "fascii",
    "read_fixed", "write_fixed", "read_key", "read_set",
    "load_pisa", "clean_pisa_codes", "clean_effort", "datasets", "main",
    "DEFAULT_FLAG_MODE", "PISA_DEFAULTS", "BELONGING", "BELONGING_KEY", "BELONGING9", "BELONGING9_KEY", "DISCIPLINE",
]
