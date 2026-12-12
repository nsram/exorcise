"""Public ITEMANAL ports. Profile functions expect already keyed answers."""

from .information import information_beta
from .io import format_ascii, read_fixed, read_key, read_set, write_fixed
from .profiles import item_profiles, mask_respondents, respondent_profiles
from .totals import cronbach_alpha, item_totals, respondent_totals, reverse_score

__all__ = [
    "cronbach_alpha",
    "information_beta",
    "format_ascii",
    "item_totals",
    "item_profiles",
    "read_fixed",
    "read_key",
    "read_set",
    "reverse_score",
    "respondent_totals",
    "respondent_profiles",
    "mask_respondents",
    "write_fixed",
]

# Short names remain available for existing scripts.
sweed_output = mask_respondents
fascii = format_ascii
rekey = reverse_score
alpha = cronbach_alpha
beta = information_beta
sweed = respondent_profiles
iweed = item_profiles
stotal = respondent_totals
itotal = item_totals
__all__ += [
    "sweed_output",
    "fascii",
    "rekey",
    "alpha",
    "beta",
    "sweed",
    "iweed",
    "stotal",
    "itotal",
]
