# History and provenance

## Origin

The item-analysis procedures in exorcise are Python ports of N. Sriram's ITEMANAL utilities: FASCII, REKEY, ALPHA, BETA (experimental), STOTAL, ITOTAL, SWEED and IWEED. N. Sriram wrote them in Turbo Pascal at the Department of Social Work and Psychology, National University of Singapore (c. 1991-1997). The user manual is ITEMANAL.DOC. Where the code and the manual differ, the port follows the code. The ports reproduce his shipped example outputs byte for byte, using the bundled Need for Affiliation (NFA) example.

## How the package came about

Version 0.1.0 (December 2026) was the first Python release of these procedures, together with response-pattern detectors for careless and insufficient-effort responding. Version 0.2.0 reorganized the code and gave the ports descriptive Python names. The short lowercase names remain as aliases. Version 0.2.1 moved this history out of the README.

## Original ITEMANAL names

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

The registry lists the same mapping: `ex.methods(kind="itemanal")` gives each entry's `original` name and `source`. See the [methods notes](docs/methods.md#historical-item-analysis) for how each procedure works.

## Data

The NFA example: data courtesy of Dr Perry Morrison, coded and entered by Chan Yi Ling, collected and shared by N. Sriram. The PISA demo subsets: OECD. See the [data notice](src/exorcise/data/DATA_NOTICE.md).
