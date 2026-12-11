# Changelog

All notable changes to exorcise. The format follows Keep a Changelog, and versions follow semantic versioning.

## [0.1.0] - 2026-12-11

First release.

### Added
- Ports of N. Sriram's ITEMANAL utilities (Department of Social Work and Psychology, National University of Singapore): FASCII, REKEY, ALPHA, BETA (experimental), STOTAL, ITOTAL, SWEED and IWEED. The ports reproduce his shipped NFA example outputs byte for byte.
- Standard detectors, added by CutScale: long-string, intra-individual response variability (IRV), psychometric antonyms, acquiescence, extreme-end avoidance, Mahalanobis distance, and the PISA effort-thermometer flag. Each detector has its own score and its own flag. There is no combined score.
- Two flag modes: "ier" (default), which matches the ier package (insufficient-effort 1.14.0), and "cutscale", which uses fixed rules.
- Option `flag_full_grid_identical` (off by default). In ier mode it also flags students whose answers on the full grid are all identical, in the long-string and IRV flags.
- API: `screen()`, `screen_pisa()`, `items_report()`, `rekey()`, `methods()`, the ports, and the command-line tool `exorcise`.
- Demo data: bundled NFA example (Need for Affiliation; data courtesy of Dr Perry Morrison; coded and entered by Chan Yi Ling; collected and shared by N. Sriram), and bundled PISA 2015 and 2018 subsets (OECD). `build_pisa_demo()` builds a subset from your own PISA file, for example PISA 2012.

### Licence
- MIT, copyright N. Sriram.
