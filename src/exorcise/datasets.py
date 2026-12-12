"""Demo data for exorcise.

Bundled (inside the package):
  load_demo("pisa2015")  3,000 random PISA 2015 students: country, six belonging items (ST034).
  load_demo("pisa2018")  3,000 random PISA 2018 students: as 2015 plus EFFORT1, EFFORT2.

  load_nfa()             N. Sriram's NFA example: Need for Affiliation, 150 students x 31 items,
                         9-point scale, 1991-92. Bundled. Credit: Data courtesy of
                         Dr Perry Morrison; coded and entered by Chan Yi Ling; collected and
                         shared by N. Sriram.
                         load_nfa(folder) or EXORCISE_NFA_DIR still read a local copy.

PISA 2012 is not bundled (the source copy on the build machine is a GPL-2 R conversion);
build your own subset from an OECD file with build_pisa_demo(). See data/DATA_NOTICE.md.
Only pandas and numpy are needed (the bundled CSV files are gzip-compressed).
"""

from __future__ import annotations

import os
from importlib import resources

import numpy as np
import pandas as pd

from . import pisa
from .itemanal import read_fixed, read_key

DEMOS = {
    "pisa2015": {
        "bundled": True,
        "description": "PISA 2015, 3,000 random students: CNT + six belonging items (1 = strongly agree .. 4)",
    },
    "pisa2018": {
        "bundled": True,
        "description": "PISA 2018, 3,000 random students: CNT + six belonging items + EFFORT1, EFFORT2 (1-10)",
    },
    "nfa": {
        "bundled": True,
        "description": "N. Sriram's NFA example (Need for Affiliation): 150 x 31, 9-point scale, 1991-92. "
        "Bundled; see data/DATA_NOTICE.md for credit.",
    },
}
PISA_CITATION = {
    2015: "OECD (2016), PISA 2015 Database, https://www.oecd.org/en/data/datasets/pisa-2015-database.html (accessed on 11 December 2026). Random subset of 3,000 students; items recoded to NaN outside 1-4.",
    2018: "OECD (2019), PISA 2018 Database, https://www.oecd.org/en/data/datasets/pisa-2018-database.html (accessed on 11 December 2026). Random subset of 3,000 students; items recoded to NaN outside 1-4, EFFORT outside 1-10.",
}
NFA_DESCRIPTION = (
    "NEED FOR AFFILIATION (NFA.RAW header). 31 items on a 9-point scale; 38 male and 112 female Introduction to "
    "Psychology students, 1991-92. 15 NAff items (2, 4, 5, 7, 11, 12, 14, 17, 18, 19, 21, 24, 26, 28, 29) are the 1s "
    "in NFA.KEY; the other 16 are NonAff items (keyed 0)."
)
NFA_SOURCE = (
    "Need for Affiliation. Data courtesy of Dr Perry Morrison; coded and entered by Chan Yi Ling; "
    "collected and shared by N. Sriram (ITEMANAL example files). The scale is cited in the data file "
    "(NFA.RAW) to Byrne and Kelley (1981), An Introduction to Personality, pp. 335-337."
)


def data_path(name: str) -> str:
    """Filesystem path of a bundled data file, e.g. data_path("pisa2018_demo.csv.gz")."""
    return str(resources.files("exorcise").joinpath("data", *name.split("/")))


def list_demos() -> dict:
    """Demo data sets, whether each is bundled, and a one-line description."""
    return {k: dict(v) for k, v in DEMOS.items()}


def load_nfa(folder: str | None = None) -> pd.DataFrame:
    """Read Sriram's NFA example (Need for Affiliation): the bundled copy by default.

    folder: optional local folder with NFA.DTA and NFA.KEY. If folder is None, the
    EXORCISE_NFA_DIR environment variable is used when set, otherwise the bundled copy.

    Returns raw answers (31 items I1..I31, 150 rows, index = subject ID) with
    df.attrs items, key, scale (1, 9), agree, description and source. NFA.DTA also has
    four hand-computed totals after the items (NAff sum, NonAff sum, the difference, and
    the difference + 129); they are not read.

    Example:
        >>> d = load_nfa()
        >>> d.shape
        (150, 31)
        >>> "Dr Perry Morrison" in d.attrs["source"], "Chan Yi Ling" in d.attrs["source"]
        (True, True)
    """
    if folder is None:
        folder = os.environ.get("EXORCISE_NFA_DIR")
    if folder is None and DEMOS["nfa"]["bundled"]:
        folder = data_path("nfa")
    if folder is None:
        raise FileNotFoundError(
            "No NFA folder: pass load_nfa(folder) with NFA.DTA and NFA.KEY, or set EXORCISE_NFA_DIR."
        )
    df = read_fixed(
        os.path.join(folder, "NFA.DTA"),
        n_items=31,
        item_start=5,
        item_width=1,
        id_start=1,
        id_width=4,
    )
    key = read_key(os.path.join(folder, "NFA.KEY"))
    df.attrs = {
        "items": list(df.columns),
        "key": key,
        "scale": (1, 9),
        "agree": "high",
        "description": NFA_DESCRIPTION,
        "source": NFA_SOURCE,
    }
    return df


def load_demo(name: str = "pisa2018", folder: str | None = None) -> pd.DataFrame:
    """Load a demo data set as raw answers (not rekeyed).

    df.attrs holds items, key (1 = positively keyed), scale, agree and source/citation,
    so screen(df, df.attrs["items"], key=df.attrs["key"], scale=df.attrs["scale"],
    agree=df.attrs["agree"]) works directly. name="nfa" reads the bundled copy by default.

    Example:
        >>> d = load_demo("pisa2015")
        >>> d.shape[0], d.attrs["scale"]
        (3000, (1, 4))
    """
    if name == "nfa":
        return load_nfa(folder)
    if name in ("pisa2015", "pisa2018"):
        cyc = int(name[-4:])
        df = pd.read_csv(data_path(f"{name}_demo.csv.gz"))
        df = df.set_index("demo_id")
        for c in pisa.BELONGING + [c for c in ("EFFORT1", "EFFORT2") if c in df.columns]:
            df[c] = df[c].astype(float)
        df.attrs = {
            "items": list(pisa.BELONGING),
            "key": dict(pisa.BELONGING_KEY),
            "scale": (1, 4),
            "agree": "low",
            "cycle": cyc,
            "description": DEMOS[name]["description"],
            "citation": PISA_CITATION[cyc],
            "pisa_codes": pisa.PISA_CODES[cyc]["belonging"],
        }
        return df
    raise ValueError(f"unknown demo {name!r}; choose from {sorted(DEMOS)}")


def build_pisa_demo(
    extract_path: str, cycle: int, n: int = 3000, seed: int = 20261211
) -> pd.DataFrame:
    """Build a small demo subset from your own PISA student extract (parquet needs pyarrow;
    CSV also works). The extract must have CNT and the six v9 belonging columns
    (outsider, friends, belong, awkward, liked, lonely), coded 1..4. Same recipe as the
    bundled files: n random rows with numpy default_rng(seed + cycle). Use it for PISA 2012
    from an OECD file you are licensed to use."""
    if cycle not in pisa.PISA_CODES or n < 1:
        raise ValueError("Choose a known PISA cycle and positive sample size")
    d = (
        pd.read_parquet(extract_path)
        if str(extract_path).endswith(".parquet")
        else pd.read_csv(extract_path)
    )
    for c in pisa.BELONGING:
        d[c] = pisa.clean_pisa_codes(d[c])
    rng = np.random.default_rng(seed + cycle)
    pick = np.sort(rng.choice(len(d), min(n, len(d)), replace=False))
    cols = ["CNT"] + list(pisa.BELONGING) + [c for c in ("EFFORT1", "EFFORT2") if c in d.columns]
    if cycle == 2012 and "grid_administered" not in d and "FORM" in d:
        d["grid_administered"] = d["FORM"].isin(["StQ Form B", "StQ Form C"])
    if "grid_administered" in d:
        cols.append("grid_administered")
    out = d.iloc[pick][cols].reset_index(drop=True)
    for c in ("EFFORT1", "EFFORT2"):
        if c in out:
            out[c] = pisa.clean_effort(out[c])
    out.insert(0, "demo_id", np.arange(1, len(out) + 1))
    return out
