# Methods and decision rules

[API guide](api.md) · [Published references](#published-references)

Each method has its own score and its own flag. There is no combined score. A flag identifies a response pattern for review. It cannot establish motivation. Distressed or lonely respondents may genuinely answer in unusual patterns, such as the same answer to every item or no use of the extremes. Look at who is flagged before excluding anyone. Read the questions, examine missingness and check the effect on substantive results before excluding records. Keep separate methods separate. For example, zero variability and a full-length run describe the same complete pattern. See [Curran (2016)](#published-references) and [Ward and Meade (2023)](#published-references).

## The ier mode

`flag_mode="ier"` (the default) matches the [ier package](https://github.com/Cameron-Lyons/ier) (insufficient-effort 1.14.0, MIT licence, by Cameron Lyons) in formulas, defaults and missing-data handling: the same scores, the same percentile cutoffs and the same chi-square flag. The test suite compares the two packages when ier is installed. ier is a test cross-check only. It is not a dependency. The `fixed` mode is this package's own set of fixed rules. Sriram's SWEED and the PISA effort flag have no ier counterpart.

## Screening methods

Pass raw answers in presentation order. The following table distinguishes the measure from the thresholds selected for this package. The two modes are configurable presets. The cited publications provide the methodological background. They do not establish universal cutoffs for a particular questionnaire.

| Selector and score | What is measured | `ier` preset | `fixed` preset | Background |
|---|---|---|---|---|
| `longstring` | Longest sequence of identical responses | Above P95 | Entire grid | Meade & Craig |
| `irv` | Within-person population SD across observed answers | Below P5 | SD = 0 | Dunn et al. |
| `psychant` | Within-person correlation of the two sides of negatively associated item pairs | Above P95 | At least 1e−12, with fallback pair discovery | Meade & Craig |
| `acquiescence` | Mean endorsement scaled to 0–1 | Above P95 | Joint agreement share = 1 | Baumgartner & Steenkamp |
| `extreme` → `extreme_share` | Proportion of observed responses at either endpoint | Below P5 | No endpoint chosen | Baumgartner & Steenkamp |
| `mahalanobis` → `mahal_d` | Distance from a complete-case group mean | D² above chi-square P95 | D² above chi-square P99.9 | Meade & Craig |
| `effort` → `effort_real` | PISA test effort reported on a 1–10 scale | 1 through 3 | 1 through 3 | ACER Snapshots 20 (low band 1–3); OECD, Annex A8; OECD (2022) |
| `sweed` → `sweed_index` | Mean absolute correlation with raw response profiles | Configured review budget | Same budget | N. Sriram's original item analysis procedure |

### Eligibility, ties and direction

Percentiles use linear interpolation of nonmissing scores. A score exactly on the percentile does not trigger a flag. Absolute thresholds include equality. For instance, `longstring_threshold=4` includes runs of four. If the 95th percentile already equals the maximum run length, zero rows can exceed it. Adding `flag_full_grid_identical=True` in `ier` mode also flags complete constant rows for the chosen run and variability measures. This option leaves the fixed rules unchanged.

The five pattern measures in the first five rows generally need one observed response in `ier` mode and at least half the grid, rounded up, in `fixed` mode. Score-specific requirements still apply. The legacy run percentile includes zero for an empty row unless `min_answered` is explicitly set. The default run can span skipped answers. Choose `longstring_na_rm=False` to break at a blank. For individually randomized surveys, restore each respondent's display order before interpreting runs.

### Pair methods

**Psychometric antonyms.** With `item_correlations="complete"`, one missing value removes that column from pair discovery. Pairwise mode uses each pair's available rows. The default correlation criterion is r ≤ −0.60. Fewer than two pairs cannot produce a score. The historical convention assigns zero to constant sides when enough pairs are present. In fixed mode, if fewer than three pairs reach the criterion, the fallback uses up to 30 most negative correlations below zero. Weak negative association is weak evidence of semantic opposition. Shared items and pair orientation can make this statistic sensitive to column order. Check `attrs["psychant_pairs"]` and `psychant_npairs` before interpreting it.

**Acquiescence.** The scale is oriented toward agreement first. Explicit `acquiescence_pairs=[("a", "b"), ("c", "d")]` control both mean endorsement and the share of complete pairs with both members above the midpoint. Each explicit pair should have opposing content. Otherwise the default mean pairs keep and reverse items in order up to the shorter list. With no pairs, it averages all observed items. The historical fixed rule uses all observed cross-key combinations when no pairs are specified. Its flag uses `acq_both_share`. Having no eligible pairs leaves that share missing. A high simple mean may reflect the trait being measured.

### Response style, distance and effort

**Endpoint avoidance.** The flag is on the low tail of endpoint use. A moderate response can be sincere. On a four-category instrument, a mix of 2s and 3s can express an internally coherent view. The exact midpoint share is necessarily zero for observed integer responses to this scale.

**Mahalanobis distance.** Only complete rows enter the covariance and mean for each group. At least two complete rows and at least as many as items are required. A singular sample covariance uses a pseudoinverse. The chi-square tail in `mahal_p` is a reference approximation with one degree of freedom per item. Estimated covariance, ordinal answers, low rank and small groups limit that interpretation. Group metadata records the complete-case count and whether the in-sample upper bound on D² allows the chosen cutoff to be exceeded. A reachable bound does not guarantee an outlier.

**Effort.** The first PISA thermometer reports actual test effort. The second asks about a hypothetical situation. The gap is the second value minus the first. A missing second column leaves the gap missing and permits use of the first. The low-effort threshold is adjustable. The default, EFFORT1 of 3 or less, is the low-effort band (1–3) that ACER uses to report PISA effort (De Bortoli, Snapshots issue 20, 2025). It is a reporting band, not a validated cutoff for careless responding. The thermometer is described in OECD (2019), Annex A8, and OECD (2022), which also discusses its weaknesses as a self-report. Self-reported test effort is indirect evidence about questionnaire behavior. It is not timing data. PISA 2015 has no effort thermometer.

Only respondent profiles and Mahalanobis distances are estimated by `group`. Percentiles and antonym pairs use the pooled sample.

## Historical item analysis

The original procedures were written by N. Sriram (Department of Social Work and Psychology, National University of Singapore, c. 1991–1997) as the ITEMANAL utilities, in Turbo Pascal. The [worked example](api.md#reproduce-the-historical-example) demonstrates the required input at each step. The user manual is ITEMANAL.DOC. Where the code and the manual differ, the port follows the code.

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

The registry lists the same mapping: `ex.methods(kind="itemanal")` gives each entry's `original` name and `source`.

- `reverse_score` reflects an item as lower + upper − response. Missing observations stay missing.
- `cronbach_alpha` uses k/(k−1) × [1 − sum of item variances / variance of prorated totals]. Eligibility is reevaluated after sparse items are removed. A zero total variance or a prorated estimate exceeding one raises an error. The item report records that error while retaining other sections. For a common complete-case sample use `analyze_items`.
- `respondent_totals` and `item_totals` rescale observed means to the corresponding retained count. They omit empty rows and columns. Very sparse responses can lead to unreliable prorated totals.
- `respondent_profiles` sorts respondents by keyed mean, forms groups and averages absolute correlations with their raw group profiles. A constant vector contributes zero. With just two varying observations the absolute correlation can be one. The score omits the direction of association.
- `item_profiles` forms groups by item means and averages signed correlations with group means. An item contributes to its own group. Use `analyze_items` for corrected item–rest correlations.

### Profile selection

The profile count is `nsel`. The last group takes the remainder. The review budget `esub` takes a nonnegative count or, for respondents, a fraction strictly between zero and one. A fraction rounds up for each eligible group. In `screen`, prefix these parameters with `sweed_`. Set `sweed_esub=0` for scores only. Group screening skips small groups with fewer than twice the requested number of profiles. It suppresses a count that would select everyone. See `attrs["sweed_groups"]`.

The historical sort can split tied means between profiles or tied scores at the review boundary. A stable sort retains input order within ties. Neither removes order sensitivity. Preserve input order for replication. `sort="auto"` uses the Pascal exchange sort up to 5,000 rows and stable sorting above that. Historical ranks count excluded rows first. Consult score availability before interpreting ranks.

### Information beta

Let k denote the number of items, H the sum of the item entropies and M the sum of mutual information over all unordered item pairs. The experimental statistic is

**beta = [k / (k − 1)] × [2M / (H + 2M)].**

The calculation uses natural logarithms, integer category codes and rows complete on all selected items. Each unique pair contributes H(a) + H(b) − H(a,b). Constant items have zero entropy. With fewer than two items, no complete rows or no information across all items, the statistic is undefined.

Relabeling categories, including reverse scoring, preserves mutual information, so beta cannot reveal a miskeyed item.

**Most of the value is estimation bias.** Empirical (plug-in) mutual information is positive even when items are unrelated, and the effect is large with many answer categories and few respondents. Check on the NFA example (31 items, 9 categories, 150 students): shuffle each keyed item independently, which removes every real association, and recompute beta. Over 50 shuffles (numpy `default_rng(20261211)`) beta has mean 0.7932 (sd 0.0012, range 0.7906–0.7957). The observed value is 0.8149. So about 97% of the reported value is plug-in bias. Compare any beta against a shuffled baseline from the same data before interpreting it. A large beta alone says nothing about reliability or correct keying. The [API guide](api.md#information-beta) has the code. BETA stays available as an experimental port of BETA.PAS. There is no bias-corrected version. See [Paninski (2003)](#published-references) for the estimation problem.

## Published references

- Baumgartner, H., & Steenkamp, J.-B. E. M. (2001). [Response styles in marketing research. A cross-national investigation](https://doi.org/10.1509/jmkr.38.2.143.18840). *Journal of Marketing Research, 38*, 143–156.
- Curran, P. G. (2016). [Methods for the detection of carelessly invalid responses in survey data](https://doi.org/10.1016/j.jesp.2015.07.006). *Journal of Experimental Social Psychology, 66*, 4–19.
- De Bortoli, L. (2025). Effort in PISA: Insights from recent data. [ACER Snapshots, issue 20](https://research.acer.edu.au/cgi/viewcontent.cgi?article=1021&context=snapshots) (April 2025). Low, moderate and high effort bands of 1–3, 4–7 and 8–10.
- Dunn, A. M., Heggestad, E. D., Shanock, L. R., & Theilgard, N. (2018). [Intra-individual response variability as an indicator of insufficient effort responding](https://doi.org/10.1007/s10869-016-9479-0). *Journal of Business and Psychology, 33*, 105–121.
- Huang, J. L., Curran, P. G., Keeney, J., Poposki, E. M., & DeShon, R. P. (2012). [Detecting and deterring insufficient effort responding to surveys](https://doi.org/10.1007/s10869-011-9231-8). *Journal of Business and Psychology, 27*, 99–114.
- Johnson, J. A. (2005). [Ascertaining the validity of individual protocols from Web-based personality inventories](https://doi.org/10.1016/j.jrp.2004.09.009). *Journal of Research in Personality, 39*, 103–129.
- Lyons, C. [ier: Insufficient Effort Responding](https://github.com/Cameron-Lyons/ier), insufficient-effort 1.14.0, MIT licence.
- Meade, A. W., & Craig, S. B. (2012). [Identifying careless responses in survey data](https://doi.org/10.1037/a0028085). *Psychological Methods, 17*, 437–455.
- Niessen, A. S. M., Meijer, R. R., & Tendeiro, J. N. (2016). [Detecting careless respondents in web-based questionnaires: Which method to use?](https://doi.org/10.1016/j.jrp.2016.04.010) *Journal of Research in Personality, 63*, 1–11.
- OECD (2019). [PISA 2018 Results, Volume I](https://doi.org/10.1787/5f07c754-en). Annex A8, *How much effort did students invest in the PISA test?*
- OECD (2022). [Developing measures of engagement in PISA](https://www.oecd.org/content/dam/oecd/en/publications/reports/2022/10/developing-measures-of-engagement-in-pisa_784ad124/2d9a73ca-en.pdf). OECD working paper.
- Paninski, L. (2003). [Estimation of entropy and mutual information](https://www.cns.nyu.edu/pub/eero/paninski-infoEst-2003.pdf). *Neural Computation, 15*, 1191–1253.
- Sriram, N. ITEMANAL item analysis utilities (Turbo Pascal), Department of Social Work and Psychology, National University of Singapore, c. 1991–1997.
- Ward, M. K., & Meade, A. W. (2023). [Dealing with careless responding in survey data](https://doi.org/10.1146/annurev-psych-040422-045007). *Annual Review of Psychology, 74*, 577–596.
