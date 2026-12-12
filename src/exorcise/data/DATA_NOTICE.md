# Data notice for the bundled demo data

## NFA example (data/nfa/): bundled

- N. Sriram's ITEMANAL example, Need for Affiliation (NFA.RAW header: "NEED FOR AFFILIATION").
  31 items, 9-point scale; 38 male and 112 female Introduction to Psychology students, 1991-92.
- Credit: Data courtesy of Dr Perry Morrison; coded and entered by Chan Yi Ling; collected and
  shared by N. Sriram.
- The scale is cited in the data file (NFA.RAW) to Byrne and Kelley (1981), An Introduction to
  Personality, pp. 335-337.
- Files: NFA.RAW, NFA.DTA, NFA.DAT, NFA.KEY, NFA1.SET, NFA2.SET, NFASWE.DAT, NFASWE.ST,
  NFAIWE.DAT, NFAIWE.IT, byte-identical to the original ITEMANAL example files.
- Read with datasets.load_nfa() (bundled copy) or datasets.load_nfa(folder) (local copy).

## PISA demo subsets (data/pisa2015_demo.csv.gz, data/pisa2018_demo.csv.gz)

- What: 3,000 randomly chosen students per cycle (numpy default_rng(20261211 + cycle)), with
  only: demo_id (new running number), CNT (country/economy code), the six sense-of-belonging
  items (ST034Q01TA-Q06TA, named outsider, friends, belong, awkward, liked, lonely; 1 = strongly
  agree .. 4 = strongly disagree; PISA missing codes set to empty), and for 2018 EFFORT1 and
  EFFORT2 (1-10; other codes empty). No student or school identifiers, weights or scores.
- Source: PISA 2015 and 2018 student questionnaire data, OECD (public-use student files
  CY6_MS_CMB_STU_QQQ for 2015 and CY07_MSU_STU_QQQ for 2018).
- Citations (required by the OECD terms):
  - OECD (2016), PISA 2015 Database, https://www.oecd.org/en/data/datasets/pisa-2015-database.html (accessed on 11 December 2026).
  - OECD (2019), PISA 2018 Database, https://www.oecd.org/en/data/datasets/pisa-2018-database.html (accessed on 11 December 2026).
- Terms: OECD Terms and Conditions, section 3 "Data", https://www.oecd.org/en/about/terms-conditions.html
  (opened 11 December 2026): "Except where additional restrictions apply as stated above, you can
  extract from, download, copy, adapt, print, distribute, share and embed Data for any purpose, even
  for commercial use. You must give appropriate credit to the OECD by using the citation associated
  with the relevant Data ... When sharing or licensing work created using the Data, you agree to
  include the same acknowledgment requirement in any sub-licenses that you grant, along with the
  requirement that any further sub-licensees do the same."
- Acknowledgment requirement passed on: anyone who redistributes these subsets must keep the
  OECD citations above and pass on the same requirement.
- The subsets are for demonstrating the code only. They are not weighted and must not be used
  for population estimates.
- PISA 2012 is not bundled: the R conversion commonly used for it (PISA2012lite) is distributed
  under GPL-2, so the chain of terms is less clear. Use datasets.build_pisa_demo() on a
  file you obtained from the OECD.
