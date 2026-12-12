# exorcise

Detect careless and insufficient-effort survey responses with pandas and NumPy.

- **Item analysis.** Python ports of N. Sriram's ITEMANAL utilities: FASCII, REKEY, ALPHA, BETA (experimental), STOTAL, ITOTAL, SWEED and IWEED. N. Sriram wrote them in Turbo Pascal at the Department of Social Work and Psychology, National University of Singapore (c. 1991-1997). The ports reproduce his shipped example outputs byte for byte. His original names map to the Python names in [the table below](#original-itemanal-names).
- **Response-pattern detectors.** Long-string, intra-individual response variability (IRV), psychometric antonyms, acquiescence, extreme-end avoidance, Mahalanobis distance and the PISA effort-thermometer flag. With `flag_mode="ier"` (the default) they match the [ier package](https://github.com/Cameron-Lyons/ier) (insufficient-effort 1.14.0, MIT licence, by Cameron Lyons) in formulas, defaults and missing-data handling. ier is used only as a cross-check in the tests. It is not a dependency.

Each detector returns its own score and its own flag. There is **no combined score**. You decide whether a pattern merits review. No function automatically deletes respondents.

A flag marks a response pattern, not a careless person. Distressed or lonely respondents may genuinely answer in unusual patterns, for example the same answer to every item. Look at who is flagged, and why, before you exclude anyone.

**Python 3.11 or later** · [API guide](https://github.com/nsram/exorcise/blob/main/docs/api.md) · [Methods and references](https://github.com/nsram/exorcise/blob/main/docs/methods.md) · [Upgrading to 0.2](https://github.com/nsram/exorcise/blob/main/docs/migration.md)

## Install

For the published package, run `python -m pip install exorcise`. For this checkout, run `python -m pip install .` from its root. Use `python -m pip install ".[parquet]"` for Parquet files.

## Start with raw answers

Each row is a respondent. Select items in the order shown to respondents. The simplest assessment needs no key, reference group or cutoff.

```python
import pandas as pd
import exorcise as ex

answers = pd.DataFrame(
    [[2, 2, 2, 2], [4, 1, 3, 2], [3, None, 3, 3], [1, 4, 2, 3]],
    columns=["q1", "q2", "q3", "q4"],
    index=["001", "002", "003", "004"],
)
result = ex.assess(answers, items=list(answers))
print(result.rows[["n_answered", "longstring", "full_grid_identical"]])
assert result.rows["longstring"].tolist() == [4, 1, 3, 1]
```

| ID | Answers | Longest run | Complete and identical |
|---|---:|---:|---|
| 001 | 4 | 4 | Yes |
| 002 | 4 | 1 | No |
| 003 | 3 | 3 | No |
| 004 | 4 | 1 | No |

For respondent 003, the default run bridges the skipped item. Pass `longstring_na_rm=False` to break the run at that position. Both settings require a complete row for `full_grid_identical`.

## Define a scale once

Suppose agreement is coded high and items q2 and q4 run opposite to the intended total. The same grid works for screening and item analysis. Both calls take **raw** responses.

```python
grid = ex.Grid(items=list(answers), scale=(1, 4), reverse=["q2", "q4"])
review = ex.assess(answers, grid=grid, flag_mode="fixed")
print(review.summary())
print(review.explain(respondent_id="001"))

report = ex.analyze_items(answers, grid=grid)
print(report.items[["n", "missing_fraction", "item_rest_r", "alpha_if_deleted"]])
assert report.n_complete == 3
```

The first respondent has a full-length run and zero variability. Both describe the same pattern. A respondent can genuinely endorse all items equally. Inspect the wording, missingness and group context before excluding anyone.

## Use the bundled examples

```python
pisa = ex.datasets.load_demo("pisa2018")
screened = ex.screen_pisa(pisa)
coverage = ex.summarize(screened)
print(coverage.loc[["sweed", "psychant", "mahalanobis"]])
assert coverage.loc["sweed", "scored"] == 2595
assert coverage.loc["sweed", "flagged"] == 79
```

The 3,000-row PISA demo has 2,497 complete grids. The default antonym rule finds no qualifying pairs, so nobody receives that score. The profile rule rounds 1% up **within each eligible country**, producing 79 flags. The generic `screen()` default instead requests five reviews per group. Keep the selected preset fixed when comparing analyses.

The PISA subsets are unweighted examples. The 1991–92 Need for Affiliation example contains 150 respondents and 31 items. See [data credits and terms](https://github.com/nsram/exorcise/blob/main/src/exorcise/data/DATA_NOTICE.md) and the [worked item analysis](https://github.com/nsram/exorcise/blob/main/docs/api.md#reproduce-the-historical-example).

## Choose an entry point

| Task | Call |
|---|---|
| Explore basic patterns without automatic flags | `assess(df, items=names)` |
| Apply rules and inspect one respondent | `assess(df, grid=grid, flag_mode="ier").explain(id)` |
| Get a DataFrame with the full set of screening columns | `screen(df, names, key=key, scale=(1, 5))` |
| Compare item quality on the same complete cases | `analyze_items(df, grid=grid)` |
| Reproduce the historical item report | `items_report(df, names, key=key, scale=(1, 5))` |
| Inspect method settings | `methods(kind="screen")` or `describe("information_beta")` |

## Command line

```bash
exorcise methods irv
exorcise screen --data answers.csv --id id --items q1,q2,q3,q4 --scale 1,4 --reverse q2,q4 --methods longstring,irv --flag-mode fixed --out flags.json
exorcise items-report --data answers.csv --items q1,q2,q3,q4 --reverse q2,q4 --scale 1,4
```

`--flag-mode` takes `ier` (default) or `fixed`. `items-report` leaves out the experimental information beta unless you add `--beta`. JSON preserves settings and rows. A CSV contains the table alone. Use `exorcise screen --help` for the full list of switches.

## Original ITEMANAL names

N. Sriram's utilities keep their original names in the documentation and in the method registry (`ex.methods(kind="itemanal")` lists them in the `original` and `source` fields). The short lowercase names are permanent aliases.

| Original name | Python function | Alias | Pascal source (SHA-256 prefix) |
|---|---|---|---|
| FASCII | `format_ascii` | `fascii` | FASCII program, header "Program sa" (5715f0de) |
| REKEY | `reverse_score` | `rekey` | REKEY.PAS (d94fa278) |
| ALPHA | `cronbach_alpha` | `alpha` | ALPHA.PAS (15f48b8f; older version 252545d5) |
| BETA (experimental) | `information_beta` | `beta` | BETA.PAS (b70d08fb) |
| STOTAL | `respondent_totals` | `stotal` | STOTAL.PAS (3170279f) |
| ITOTAL | `item_totals` | `itotal` | ITOTAL.PAS (2c14b33a) |
| SWEED | `respondent_profiles` | `sweed` | SWEED.PAS (152f381c) |
| SWEED, output step | `mask_respondents` | `sweed_output` | SWEED.PAS (152f381c) |
| IWEED | `item_profiles` | `iweed` | IWEED.PAS (e61e9a80; older version 4ee0a7ec) |

The user manual is ITEMANAL.DOC. Where the code and the manual differ, the port follows the code.

## Attribution

- **ITEMANAL.** N. Sriram, "Item Analysis Utilities", Department of Social Work and Psychology, National University of Singapore (c. 1991-1997).
- **ier.** The detectors follow the [ier package](https://github.com/Cameron-Lyons/ier) (insufficient-effort 1.14.0, MIT licence, Cameron Lyons) and the literature: Meade and Craig (2012), Curran (2016), Huang et al. (2012), Dunn et al. (2018), Niessen et al. (2016) and Baumgartner and Steenkamp (2001).
- **PISA effort flag.** `effort_low_flag` marks EFFORT1 of 3 or less. The cutoff is the low-effort band (1-3) in ACER Snapshots issue 20 (De Bortoli, April 2025). The thermometer itself is described in OECD (2019), PISA 2018 Results Volume I, Annex A8, and OECD (2022), "Developing measures of engagement in PISA". It is a self-report, not timing data.
- **Data.** NFA example: data courtesy of Dr Perry Morrison, coded and entered by Chan Yi Ling, collected and shared by N. Sriram. PISA demo subsets: OECD. See [data credits and terms](https://github.com/nsram/exorcise/blob/main/src/exorcise/data/DATA_NOTICE.md).
- Full references and decision rules: [methods](https://github.com/nsram/exorcise/blob/main/docs/methods.md).

MIT license. Copyright © 2026 N. Sriram. The bundled data have separate terms. See [contributing and testing](https://github.com/nsram/exorcise/blob/main/CONTRIBUTING.md).
