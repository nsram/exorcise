# Moving from 0.1.0 to 0.2.0

Existing lowercase imports and output column names remain available, including imports from `exorcise.core`. Prefer `import exorcise as ex` in new code.

**Change the fixed-rule preset name** in Python, notebooks and saved configurations to `flag_mode="fixed"`. On the command line use `--flag-mode fixed`. The 0.1.0 label for this preset is no longer accepted and there is no alias. The rules are unchanged: on the PISA 2012, 2015 and 2018 student files the `fixed` flags are identical to the 0.1.0 flags of that preset. The default `"ier"` preset remains available.

## Name changes

| Existing call | Preferred function | Expected input |
|---|---|---|
| `fascii` | `format_ascii` | Text |
| `rekey` | `reverse_score` | Raw answers, key, bounds |
| `alpha` | `cronbach_alpha` | Keyed answers |
| `beta` | `information_beta` | Integer categories |
| `stotal` | `respondent_totals` | Keyed answers |
| `itotal` | `item_totals` | Item responses |
| `sweed` | `respondent_profiles` | Keyed answers and original key |
| `sweed_output` | `mask_respondents` | Keyed answers and profile result |
| `iweed` | `item_profiles` | Keyed answers |

These pairs are aliases for the same functions. For example, `ex.alpha is ex.cronbach_alpha` is true. Method selectors, including `methods="sweed"`, and existing result fields such as `sweed_index` retain their spelling.

## Choose a migration path

- Keep `screen` and `screen_pisa` when a downstream pipeline expects DataFrames with boolean flags. Use `summarize(rows)` for coverage.
- Use `assess` to start with descriptive scores. Set a mode to request nullable flags. Use `Grid` to reuse named reversals, bounds and agreement direction.
- Keep `items_report` to reproduce prorated totals and historical alpha. Use `analyze_items` for a complete-case table with item–rest correlations. The two estimates can differ when data are missing.
- `items_report` and the `items-report` command no longer include the experimental information beta unless you ask for it (`include_beta=True`, `--beta`). `information_beta` itself still returns the rounded matrix by default; `return_information=False` skips it. `analyze_items` omits beta unless requested.
- The original ITEMANAL names (FASCII, REKEY, ALPHA, BETA, STOTAL, ITOTAL, SWEED, IWEED) map to the descriptive names in [the table](methods.md#historical-item-analysis).
- `methods(kind="screen")` restricts discovery to selectors. The historical functions now have kind `"itemanal"`. Use the `function` field to get the descriptive Python name.

## Check inputs before rerunning old analyses

1. Map numeric missing codes to missing values. Pass the actual bounds, including `scale=(1, 9)` for the affiliation example. Unknown text, infinities and out-of-range numbers raise errors.
2. Use unique column names and an exact binary key. Provide a scale with the key in `items_report`. `items_report(subjects=...)` now filters every section, not just the item totals. For NFA subjects 1–49 alpha changes from 0.7844 to 0.6889. Numeric selections of ambiguous IDs fail.
3. Use `confidence=0.99` for a nominal 1% upper-tail rule. Unknown options are rejected. Explicit `min_answered` also applies to the long-string decision. Explicit agreement pairs now control both joint agreement and the pair mean.
4. Review group metadata for skipped or all-inclusive budgets. Profile masks align by unique ID. Preserve the original row order if reproducing historical ties.
5. `items-report` writes JSON only. The CLI preserves padded CSV IDs, understands JSON booleans and rejects a missing explicit ID. Empty score distributions now report a null percentile cutoff.

For a side-by-side comparison, archive the original outputs and rerun on the same input order. Compare method-specific scores, coverage, thresholds and decisions. [Method notes](methods.md) explain how each is computed.
