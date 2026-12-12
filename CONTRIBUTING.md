# Developing exorcise

Use a virtual environment with Python 3.11 or later. From the repository root run the following commands.

```bash
python -m pip install -e ".[test]" ruff build twine
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

For the optional software comparison tests use `python -m pip install "insufficient-effort==1.14.0"` and rerun pytest. This dependency is used only in tests. The published background for each screening measure is in [methods](docs/methods.md).

## Where to make changes

| Concern | Module |
|---|---|
| Public exports and compatibility | `__init__.py`, `core.py` |
| Grid definition, shared input validation | `grid.py`, `_validation.py` |
| Scoring, pattern calculations, distance helpers | `screening.py`, `detectors.py`, `_stats.py` |
| Option defaults, method descriptions, validation | `registry.py` |
| Summaries, item analysis, JSON | `assessment.py`, `reports.py`, `serialization.py` |
| Historical algorithms and file formats | `itemanal/` |
| Survey presets and demo loaders | `pisa.py`, `datasets.py` |
| Command line | `cli.py`, `__main__.py` |

For a new detector, register its score first and its flag last in the column list, give a published reference, specify defaults and validate its options. Add a test with a defined score, a missing-input case and a threshold tie. Update the [method table](docs/methods.md). The README and API examples execute during pytest.

The NFA regression suite checks original data outputs byte for byte, normalized text for totals, numeric alpha and an ASCII round trip. Keep the bundled fixture files unchanged. The optional `EXORCISE_NFA_DIR` variable selects a local historical copy.

## Build checks

The package version lives in `src/exorcise/_version.py`. Update the changelog before publishing. Build from a clean checkout, check the artifacts, then install the built wheel in a fresh environment and run the tests again.

```bash
python -m build
python -m twine check --strict dist/*
```

The repository's release workflow publishes when a matching version tag is pushed. A branch push alone runs CI.
