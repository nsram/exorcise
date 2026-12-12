# API guide

[Overview](../README.md) · [Scoring and references](methods.md) · [Migration](migration.md)

## Prepare your data

Keep a unique, nonmissing respondent ID as the index. Store the original survey responses before any reversals. Convert known missing codes explicitly. Leave unrecognized codes visible so the validator identifies them.

```python
from io import StringIO
import pandas as pd
import exorcise as ex

csv = StringIO("id,a,b,c,d\n001,1,4,1,4\n002,2,3,2,3\n003,3,2,3,2\n004,2,99,2,3\n")
data = pd.read_csv(csv, dtype={"id": "string"}, na_values=[99]).set_index("id")
grid = ex.Grid(items=["a", "b", "c", "d"], scale=(1, 4), reverse=["b", "d"])
assert grid.key == {"a": 1, "b": 0, "c": 1, "d": 0}
```

`Grid` is an immutable specification. The default agreement end is `"high"`. Use `agree="low"` when the lowest number means strongest agreement. Reverse an item only when its numeric direction conflicts with the desired total. On PISA belonging, agreeing with *lonely* is coded low, so the score for *lonely* already rises with belonging.

## Assess respondents

```python
scores = ex.assess(data, grid=grid)
assert scores.settings["flag_mode"] is None
print(scores.rows)
review = ex.assess(data, grid=grid, methods=["longstring", "irv", "extreme"],
                   flag_mode="ier", longstring_threshold=3)
print(review.summary())
print(review.explain("004"))
```

Supply exactly one of `items` and `grid`. The default methods are `longstring` and `irv`. A grid supplies bounds for response style and profile methods. An assessment without a mode returns scores, the missing fraction and complete-grid identity, with no flag columns. It treats an empty run and the SD of fewer than two answers as unavailable.

- `rows` preserves ID and order. Selecting `flag_mode="ier"` or `"fixed"` adds nullable flags. Missing flags indicate that the method could not make a decision for the row.
- `summary()` lists the score behind each rule, scored and unscored counts, flags and global skip reasons. A scored row may still fail a minimum-answer rule.
- `settings` records methods, key, bounds, parameters, cutoffs, group and diagnostics. Use `ex.to_jsonable(review.rows)` to export both rows and settings.
- `explain(respondent_id)` returns one respondent's scores and decisions. Profile ranks, selection budgets and selected antonym pairs appear where applicable.

### DataFrame interface

```python
rows = ex.screen(data, grid.items, key=grid.key, scale=grid.scale,
                 methods=["longstring", "irv"], longstring_na_rm=False)
print(ex.summarize(rows))
print(rows.attrs["cutoffs_used"])
assert list(rows.index) == ["001", "002", "003", "004"]
```

`screen` defaults to all eight methods, mode `"ier"` and scale `(1, 4)`. Pass the actual bounds for other scales. The legacy DataFrame uses ordinary boolean flags with False for unavailable decisions. Read the scores and `attrs["skipped"]` before interpreting zeros. The legacy run score for a blank grid is zero, and a single observation gives IRV zero.

`methods` accepts one name, an ordered list, or `"all"`. Use `ex.methods("screen")` for method descriptions, output fields and parameter defaults. Use `ex.describe("flag_modes")["params"]` for both presets. Set a fixed threshold to `None` to use the corresponding percentile instead. A misspelled option raises an error.

## Analyze items

```python
analysis = ex.analyze_items(data, grid=grid, include_beta=True)
assert analysis.n_complete == 3
assert abs(analysis.alpha - 1) < 1e-12
print(analysis.items)
print(analysis.beta)
```

Counts, missing fractions and means use each item's observed values after scoring. Alpha, corrected item–rest correlation and alpha after removing each item use one shared set of complete rows. Constant totals or insufficient data yield NaN for the affected statistics. Experimental information beta is off by default. If requested, the modern report returns its summary without a matrix.

For a legacy, JSON-ready report, use `items_report(df, items, key=..., scale=...)`. It retains proration (ALPHA, ITOTAL, IWEED and STOTAL; see [the original names](methods.md#historical-item-analysis)). The experimental information beta is left out unless you pass `include_beta=True`; add `return_information=False` to leave out its matrix. Read [the beta notes](methods.md#information-beta) before using it.

The optional `subjects` selection **filters every section**: alpha, beta, item totals, item profiles and respondent totals all use only the selected respondents. In 0.1.0 it applied to the item totals only. On the NFA example, `subjects=range(1, 50)` changes alpha from 0.7844 (all 150 students) to 0.6889 (49 students). To get item totals for a subset and keep every other section on the full sample, call `item_totals(keyed, items, subjects=...)` directly. Integer selections support historical numeric IDs. Use strings for exact matching. Each unavailable section explains why.

## Reproduce the historical example

The bundled Need for Affiliation data come courtesy of Dr Perry Morrison, coded and entered by Chan Yi Ling, collected and shared by N. Sriram. They are the original 31-item example on a 1–9 scale. The scoring key keeps fifteen items and reverses sixteen.

```python
import exorcise as ex

raw = ex.datasets.load_nfa()
names = raw.attrs["items"]
key = raw.attrs["key"]
keyed = ex.reverse_score(raw, key, (1, 9), names)
alpha = ex.cronbach_alpha(keyed, names)
assert round(alpha["alpha"], 4) == 0.7844

profiles = ex.respondent_profiles(keyed, names, key, (1, 9), nsel=2, esub=5)
assert profiles.index[profiles.sweed_weeded].tolist() == ["025", "130", "138", "142", "146"]
masked = ex.mask_respondents(keyed, names, profiles)
items = ex.item_profiles(masked, names, nsel=1, esub=2)
assert items.index[items.iweed_weeded].tolist() == ["I1", "I8"]
print(ex.respondent_totals(masked).head())
print(ex.item_totals(masked).head())
```

Each low-level profile function expects keyed answers. The respondent function also needs the original key and bounds so it can form raw profiles. The masking step is optional and returns a copy. With `esub=0`, no eligible scores are selected. Excluded records are still masked if you explicitly call `mask_respondents`.

### Information beta

```python
summary = ex.information_beta(keyed, return_information=False)
assert round(summary["beta"], 4) == 0.8149
full = ex.information_beta(keyed)
assert len(full["information"]) == len(names)
```

The matrix contains marginal entropies and pairwise mutual information rounded to six decimals. Computation uses full precision. Categories must be integer-coded. The function uses complete rows and returns `n_used`. An undefined estimate has a reason, with NaN converted to null by `to_jsonable`. Consult [the interpretation notes](methods.md#information-beta) before using this statistic.

Most of the NFA value is estimation bias. Shuffle every item independently, which removes all real association, and beta stays close to the observed value:

```python
import numpy as np

rng = np.random.default_rng(20261211)
baseline = []
for _ in range(50):
    shuffled = keyed.copy()
    for name in names:
        shuffled[name] = rng.permutation(shuffled[name].to_numpy())
    baseline.append(ex.information_beta(shuffled, names, return_information=False)["beta"])
print(round(float(np.mean(baseline)), 4), round(summary["beta"], 4))
assert abs(np.mean(baseline) - 0.7932) < 0.001
assert summary["beta"] - np.mean(baseline) < 0.03
```

The 50 shuffles average 0.7932 against 0.8149 observed. Compare any beta with a shuffled baseline like this before interpreting it.

## PISA data

```python
pisa = ex.datasets.load_demo("pisa2018")
result = ex.screen_pisa(pisa, flag_mode="fixed")
assert result.attrs["group"] == "CNT"
print(result.attrs["sweed_groups"][:2])
print(result.attrs["mahalanobis_groups"][:2])
```

The bundled PISA 2015 and 2018 subsets each contain 3,000 unweighted rows. The 2018 file includes effort responses. Use them to try the software. For research, use the original survey files and the appropriate survey design.

For your own extract, map columns in the order below. Raw names are available via `ex.PISA_CODES[cycle]["belonging"]`, a mapping from internal names to source codes.

| Internal name | 2012 | 2015 and 2018 |
|---|---|---|
| outsider | ST87Q01 | ST034Q01TA |
| friends | ST87Q02 | ST034Q02TA |
| belong | ST87Q03 | ST034Q03TA |
| awkward | ST87Q04 | ST034Q04TA |
| liked | ST87Q05 | ST034Q05TA |
| lonely | ST87Q06 | ST034Q06TA |

```python
# A small synthetic extract illustrates the renaming step.
mapping = ex.PISA_CODES[2018]["belonging"]
source = pd.DataFrame({column: [1, 4, 9] for column in mapping.values()})
source["CNT"] = "demo"
renamed = source.rename(columns={code: name for name, code in mapping.items()})
for name in mapping:
    renamed[name] = ex.clean_pisa_codes(renamed[name])
assert renamed["friends"].isna().sum() == 1
```

Use `datasets.build_pisa_demo(path, cycle, n=3000, seed=20261211)` on a renamed CSV or Parquet extract containing `CNT` and those six columns. Preserve `grid_administered` or supply the 2012 `FORM` labels when sampling. Set the returned `demo_id` as index for durable IDs.

`load_pisa(cycle, path=..., grids=("belonging",))` reads renamed Parquet. The default grids also require five discipline columns. For 2012, the loader uses the form labels `StQ Form B` and `StQ Form C`. For the nine-item version, give a verified row-aligned `st87_path` with ST87Q01 through ST87Q09 and choose `screen_pisa(d, grid="belonging9")`. Match identifiers before producing the two files. The loader checks row count and the first six responses, which do not uniquely identify students.

## File formats and CLI

- `read_fixed` uses 1-based field positions, skips short rows and follows historical integer conventions. Set `decimal_fields=True` for decimal fields written by `write_fixed(..., decimals=...)`. A lone dot means missing. Overflow raises an error.
- `read_key` reads a first line of space-separated zeros and ones. `read_set` returns historical 1-based selections. `format_ascii` preserves the original field and decimal truncation rules.
- Use `--key 1,0,1,0` or `--reverse b,d`. JSON values such as `--cutoff longstring_na_rm=false` are typed. Use `--cutoff confidence=0.99` for Mahalanobis distance. CSV import preserves leading zeros in ID columns.
- `items-report` emits JSON. It leaves out the experimental information beta unless you add `--beta`; with it, `--no-matrix` drops the matrix. `screen --out flags.csv` writes a table without metadata. To retain the settings use `--out flags.json`.
