# Changelog

## [0.2.1] - 2026-12-11

### Changed

- Moved the package history and the original ITEMANAL program names into HISTORY.md; README links to it. No code changes.

## [0.2.0] - 2026-12-11

### Breaking changes

- `flag_mode="cutscale"` is renamed `"fixed"` (CLI: `--flag-mode fixed`). There is no alias; the old label raises an error. The rules are unchanged: on the PISA 2012, 2015 and 2018 student files the `fixed` flags are identical to the 0.1.0 `cutscale` flags.
- `items_report(subjects=...)` now filters every section (alpha, beta, item totals, item profiles, respondent totals). In 0.1.0 it applied to the item totals only. Example: on the NFA data, subjects 1-49 change alpha from 0.7844 to 0.6889.
- Strict validation. Answers outside the scale, non-numeric answers, unknown options (a misspelled cutoff used to be ignored), duplicate method names, a malformed key, and a group column with missing values now raise `ValueError`. `items_report` with a key but no scale raises too.
- SWEED guard. When the review count would select every eligible respondent in a group, nobody in that group is flagged (see `attrs["sweed_groups"]`). In the 3,000-row PISA 2015 demo this changes 5 flags (one small country); the full PISA files are unaffected.
- `methods()` registry shape. The historical ports now have `kind="itemanal"` (was `"items_report/port"`) with `alias`, `function`, `original` and `source` fields, and `respondent_profiles` and `sweed_output` entries are listed. `methods()` takes an optional `kind`. Result attributes of the item-analysis ports use lowercase labels (`"sweed"` and `"iweed"`; they were `"SWEED"` and `"IWEED"`).
- The command line errors when `--id` names a column that is not in the file (0.1.0 ignored it). Error messages changed.
- `items_report` and `items-report` no longer include the experimental information beta unless you pass `include_beta=True` or `--beta`.

### Renamed functions (the old names remain as aliases)

| Original ITEMANAL name | New name | Old alias |
|---|---|---|
| FASCII | `format_ascii` | `fascii` |
| REKEY | `reverse_score` | `rekey` |
| ALPHA | `cronbach_alpha` | `alpha` |
| BETA | `information_beta` | `beta` |
| STOTAL | `respondent_totals` | `stotal` |
| ITOTAL | `item_totals` | `itotal` |
| SWEED | `respondent_profiles` | `sweed` |
| SWEED, output step | `mask_respondents` | `sweed_output` |
| IWEED | `item_profiles` | `iweed` |

### Added

- `assess`, `Grid`, `summarize`, `describe` and `analyze_items` for exploratory screening, named reversals, score coverage and complete-case item diagnostics. There is still no combined score.
- Optional information matrix (`return_information=False` skips it) and CLI controls for named reversals (`--reverse`), `--beta`, `--no-matrix` and `--version`.
- Executable documentation, published method references, a migration guide and regression tests. The README and docs credit the ier package (insufficient-effort 1.14.0, Cameron Lyons, MIT) and list N. Sriram's original ITEMANAL names with their Pascal sources.
- The BETA notes state that on the NFA data most of the value is estimation bias: 50 independent shuffles of the items average 0.7932 against 0.8149 observed.

### Changed

- Split the implementation into focused modules; `exorcise.core` keeps the old imports working.
- Information beta is computed from marginal and joint entropies, visiting each item pair once. The result is unchanged (NFA: 0.814864). Only the reported matrix is rounded.
- Reject invalid scales, keys, responses, cutoffs and review counts. See the [migration guide](docs/migration.md).
- Reworded the data notice and dataset docstrings.

### Fixed

- Align respondent masks by ID. Preserve leading zeros in CSV identifiers.
- Handle sparse item reports, constant totals, missing effort columns and empty percentile distributions. Information beta no longer crashes on one item or no complete rows.
- Respect explicit pairs when computing joint agreement. Evaluate chi-square tails without the old distance cap.
- Parse CLI boolean options correctly and reject unsupported output formats.

## [0.1.0] - 2026-12-11

- First Python release of N. Sriram's original item analysis procedures and additional response-pattern diagnostics.
- Separate scores and flags, percentile and fixed-rule presets, optional full-grid identity checks and a command-line interface.
- Bundled Need for Affiliation example and unweighted PISA 2015 and 2018 demonstration samples.
- MIT license for code. Data have separate credits and terms.
