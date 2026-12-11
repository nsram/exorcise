# exorcise

Screening for careless or insufficient-effort responding in questionnaire data.
Version 0.1.0.

- **Part A: ports of N. Sriram's ITEMANAL utilities**: FASCII, REKEY, ALPHA, BETA (experimental),
  STOTAL, ITOTAL, SWEED and IWEED. N. Sriram wrote them in Turbo Pascal at the Department of Social Work
  and Psychology, National University of Singapore (c. 1991-1997). His names, rules and defaults
  are kept. The ports reproduce his shipped example outputs byte for byte.
- **Part B: standard detectors, added by CutScale** (not part of Sriram's originals): long-string,
  intra-individual response variability (IRV), psychometric antonyms, acquiescence, extreme-end
  avoidance, Mahalanobis distance, and the PISA effort-thermometer flag. The scores and the default flags
  match the ier package (insufficient-effort 1.14.0, MIT, Cameron Lyons).

Each detector writes its own score and its own flag. There is **no combined score**.
A flag marks a response pattern, not a careless person. Students who are lonely or distressed
may really answer in unusual ways. Look at who gets flagged before you drop anyone.

Runtime dependencies are numpy and pandas only.

## Install

```
pip install exorcise
```

## Quick start

```python
import exorcise as ex

d = ex.datasets.load_demo("pisa2018")          # 3,000 PISA 2018 students, six belonging items + effort
res = ex.screen(d, d.attrs["items"], key=d.attrs["key"], scale=(1, 4),
                agree="low", group="CNT")       # flag_mode="ier" is the default
res.filter(like="_flag").sum()                  # one column per detector
res.attrs["cutoffs_used"]                       # the cutoff each flag used

res2 = ex.screen_pisa(d, flag_mode="cutscale")  # Sriram's PISA settings, fixed-rule flags
nfa = ex.datasets.load_nfa()                    # Sriram's Need for Affiliation example (bundled)
# nfa = ex.datasets.load_nfa("path/to/NFA/files")  # or read a local copy
ex.sweed(ex.rekey(nfa, nfa.attrs["key"], (1, 9)), nfa.attrs["items"], nfa.attrs["key"], (1, 9), nsel=2, esub=5)
ex.items_report(nfa, nfa.attrs["items"], key=nfa.attrs["key"], scale=(1, 9))   # ALPHA, BETA, ITOTAL, IWEED, STOTAL
ex.methods()                                    # machine-readable registry for agents
```

Command line:

```
exorcise methods
exorcise screen --data answers.csv --items a,b,c,d --key 1,0,1,0 --scale 1,4 --out flags.csv
exorcise items-report --data answers.csv --items a,b,c,d --key 1,0,1,0 --scale 1,4
```

## API

| Function | What it does |
|---|---|
| screen(df, items, key, scale, methods="all", group=None, flag_mode="ier", **cutoffs) | Per-row scores and separate flags for every detector. |
| screen_pisa(d, grid="belonging6", flag_mode="ier") | screen() with Sriram's PISA settings: agree="low", per-country SWEED (nsel 2, esub 1%) and Mahalanobis. |
| items_report(df, items, key, scale) | Sriram's item-level ports as JSON: ALPHA, BETA (experimental), ITOTAL, IWEED, STOTAL. |
| rekey(df, key, scale) | REKEY: newscore = Maxscale + Minscale - oldscore for items keyed 0. |
| methods() | Registry of detectors and ports, their parameters and output columns. |
| sweed, iweed, alpha, beta, stotal, itotal, fascii | Sriram's ports under his names. |
| read_fixed, write_fixed, read_key, read_set | ITEMANAL file formats. |
| datasets.load_demo(name), datasets.build_pisa_demo(...) | Bundled demo data; build your own PISA subset. |

Flag modes: "ier" (default) copies ier's percentile flags (95th / 5th percentile, exclusive).
"cutscale" uses fixed rules: a run as long as the whole grid, IRV = 0, antonym r > 0 with a
fallback to the most negative item pairs, agreeing with both items of every pair, no endpoint used,
and Mahalanobis at 0.999.

### Option: flag_full_grid_identical (off by default)

```python
res = ex.screen(d, d.attrs["items"], key=d.attrs["key"], scale=(1, 4), agree="low", group="CNT",
                flag_full_grid_identical=True)
```

On the command line: `exorcise screen ... --flag-full-grid-identical`.

When True in ier mode, `longstring_flag` and `irv_flag` are also set for every student whose answers
on the full grid are all identical: all items answered, all the same value. A row with a missing item
is not counted as full-grid identical.

The gap it fixes: ier's percentile flags are exclusive (above the 95th percentile, below the 5th).
When many students give identical answers, the percentile lands on the longest possible run (the
whole grid) or on IRV = 0, and no identical-answer student is flagged. In the PISA injection study,
ier mode caught 0% of planted straight-liners (r3-phase2-report.md). With the option on, all of them
are flagged. The option is off by default, so the default stays identical to ier. In cutscale mode it
changes nothing, because the fixed rules already flag these students. It adds no column and no
combined score. The same caution applies: a lonely or distressed student may give the same answer to
every item honestly.

## Demo data

- NFA (bundled): N. Sriram's ITEMANAL example, **Need for Affiliation** (NFA.RAW: "NEED FOR AFFILIATION").
  It has 31 items on a 9-point scale, from 38 male and 112 female Introduction to Psychology students, 1991-92.
  The 15 NAff items (2, 4, 5, 7, 11, 12, 14, 17, 18, 19, 21, 24, 26, 28, 29) are the 1s in NFA.KEY. The other
  16 are NonAff. Credit: Data courtesy of Dr Perry Morrison; coded and entered by Chan Yi Ling; collected and
  shared by N. Sriram. The scale is cited in the data file to Byrne and Kelley (1981), An Introduction to
  Personality, pp. 335-337. `datasets.load_nfa()` reads the bundled copy. `datasets.load_nfa(folder)`, or the
  EXORCISE_NFA_DIR environment variable, reads a local copy instead.
- pisa2015, pisa2018: 3,000 random students per cycle, with country and the six sense-of-belonging
  items (2018 also has EFFORT1 and EFFORT2). OECD data, redistributed with attribution under the
  OECD Terms and Conditions: OECD (2016), PISA 2015 Database; OECD (2019), PISA 2018 Database.
  The subsets are not weighted. They are for trying the code, not for estimates.
- PISA 2012 is not bundled. Use datasets.build_pisa_demo() on a file you got from the OECD.

See src/exorcise/data/DATA_NOTICE.md for the full terms and citations.

## Attribution

- ITEMANAL: N. Sriram, "Item Analysis Utilities", Department of Social Work and Psychology,
  National University of Singapore. The Python ports and the added detectors were written by CutScale
  for N. Sriram.
- Added detectors follow ier (https://github.com/Cameron-Lyons/ier) and the literature: Meade and Craig (2012),
  Curran (2016), Huang et al. (2012), Dunn et al. (2018).
- PISA demo data: OECD (see above).

## Licence

MIT (chosen by N. Sriram, Dec 11, 2026). Copyright (c) 2026 N. Sriram. See LICENSE.
The bundled data have their own terms and credits (DATA_NOTICE.md).

## Tests

```
pip install pytest
pytest                                       # NFA byte-for-byte regressions use the bundled NFA data
                                             # (set EXORCISE_NFA_DIR to test a local copy instead);
                                             # ier parity tests run when ier is installed
```
