"""Compatibility imports for callers of exorcise.core in 0.1.

New code should import from exorcise or exorcise.itemanal directly.
"""

from . import *  # noqa: F403
from ._stats import chi2_sf_vec as chi2_sf_vec

if __name__ == "__main__":
    from .cli import main

    raise SystemExit(main())
