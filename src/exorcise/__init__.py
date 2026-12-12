"""Survey response screening and item analysis.

>>> import exorcise as ex
>>> d = ex.datasets.load_demo("pisa2018")
>>> result = ex.screen_pisa(d)
>>> int(result["sweed_flag"].sum())
79
"""

from . import datasets, itemanal
from ._stats import chi2_ppf, chi2_sf
from ._version import __version__
from .assessment import Assessment, assess, summarize
from .cli import main
from .grid import Grid
from .itemanal import (
    alpha,
    beta,
    cronbach_alpha,
    fascii,
    format_ascii,
    information_beta,
    item_profiles,
    item_totals,
    itotal,
    iweed,
    mask_respondents,
    read_fixed,
    read_key,
    read_set,
    rekey,
    respondent_profiles,
    respondent_totals,
    reverse_score,
    stotal,
    sweed,
    sweed_output,
    write_fixed,
)
from .pisa import (
    BELONGING,
    BELONGING9,
    BELONGING9_KEY,
    BELONGING_KEY,
    DISCIPLINE,
    PISA_CODES,
    PISA_DEFAULTS,
    PISA_MISSING,
    clean_effort,
    clean_pisa_codes,
    load_pisa,
    screen_pisa,
)
from .registry import DEFAULT_FLAG_MODE, describe, methods
from .reports import ItemAnalysis, analyze_items, items_report
from .screening import screen
from .serialization import to_jsonable

__all__ = [
    "__version__",
    "datasets",
    "itemanal",
    "assess",
    "Assessment",
    "summarize",
    "Grid",
    "screen",
    "methods",
    "describe",
    "screen_pisa",
    "analyze_items",
    "ItemAnalysis",
    "items_report",
    "to_jsonable",
    "main",
    "load_pisa",
    "clean_effort",
    "clean_pisa_codes",
    "chi2_ppf",
    "chi2_sf",
    "BELONGING",
    "BELONGING_KEY",
    "BELONGING9",
    "BELONGING9_KEY",
    "DISCIPLINE",
    "PISA_CODES",
    "PISA_DEFAULTS",
    "PISA_MISSING",
    "DEFAULT_FLAG_MODE",
    "alpha",
    "beta",
    "cronbach_alpha",
    "fascii",
    "format_ascii",
    "information_beta",
    "item_profiles",
    "item_totals",
    "itotal",
    "iweed",
    "read_fixed",
    "read_key",
    "read_set",
    "rekey",
    "respondent_profiles",
    "respondent_totals",
    "reverse_score",
    "stotal",
    "sweed",
    "sweed_output",
    "mask_respondents",
    "write_fixed",
]
