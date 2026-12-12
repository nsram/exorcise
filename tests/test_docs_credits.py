"""The documentation keeps its credits, original names and caveats."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "HISTORY.md", "docs/api.md", "docs/methods.md", "docs/migration.md"]
OLD_PRESET = "cuts" + "cale"
ORIGINAL_NAMES = ["FASCII", "REKEY", "ALPHA", "BETA", "STOTAL", "ITOTAL", "SWEED", "IWEED"]


def text(path):
    return (ROOT / path).read_text(encoding="utf-8")


@pytest.mark.parametrize("path", ["README.md", "docs/methods.md"])
def test_ier_credit(path):
    t = text(path)
    for needle in (
        "Cameron Lyons",
        "https://github.com/Cameron-Lyons/ier",
        "insufficient-effort 1.14.0",
        "MIT",
    ):
        assert needle in t, (path, needle)
    assert "formulas, defaults and missing-data handling" in t


def test_original_names_and_sources_in_history():
    t = text("HISTORY.md")
    for name in ORIGINAL_NAMES:
        assert re.search(rf"\b{name}\b", t), name
    for source in ("SWEED.PAS", "IWEED.PAS", "BETA.PAS", "ALPHA.PAS", "REKEY.PAS", "ITOTAL.PAS"):
        assert source in t, source
    for digest in ("5715f0de", "d94fa278", "15f48b8f", "b70d08fb", "3170279f", "2c14b33a"):
        assert digest in t, digest
    assert "N. Sriram" in t
    assert "National University of Singapore" in t
    assert "Department of Social Work and Psychology" in t


def test_readme_links_to_history_and_leaves_provenance_there():
    t = text("README.md")
    assert "[HISTORY.md](HISTORY.md)" in t
    assert "National University of Singapore" not in t
    assert ".PAS" not in t
    for name in ORIGINAL_NAMES:
        assert not re.search(rf"\b{name}\b", t), name
    assert "HISTORY.md" in text("docs/methods.md")


def test_readme_caveats_and_data_credits():
    t = text("README.md")
    assert "no combined score" in t.lower()
    assert "Distressed or lonely respondents may genuinely answer" in t
    assert "ACER Snapshots issue 20" in t
    assert "OECD (2019)" in t and "OECD (2022)" in t
    assert "Dr Perry Morrison" in t and "Chan Yi Ling" in t
    assert "OECD" in t


def test_beta_docs_state_the_shuffle_result():
    t = text("docs/methods.md")
    assert "0.7932" in t and "0.8149" in t
    assert "shuffled baseline" in t
    assert "no bias-corrected" in t.lower()


def test_no_old_preset_label_in_docs_or_package():
    files = [ROOT / p for p in DOCS]
    files += [p for p in (ROOT / "src").rglob("*") if p.suffix in {".py", ".md"}]
    files += list((ROOT / "tests").glob("*.py")) + [
        ROOT / "CONTRIBUTING.md",
        ROOT / "pyproject.toml",
    ]
    for path in files:
        assert OLD_PRESET not in path.read_text(encoding="utf-8").lower(), path


def test_old_preset_label_only_in_changelog_breaking_section():
    changelog = text("CHANGELOG.md")
    breaking = changelog.split("### Breaking changes")[1].split("###")[0]
    rest = changelog.replace(breaking, "")
    assert OLD_PRESET in breaking.lower()
    assert OLD_PRESET not in rest.lower()


def test_no_internal_references():
    # Words are split so that this file does not contain them itself.
    banned = [
        "tech" + "soc",
        "gr" + "ok",
        "chat" + "gpt",
        "as" + "tra",
        "approved dec",
        "approval (",
    ]
    for path in (
        [ROOT / p for p in DOCS]
        + list((ROOT / "src").rglob("*.md"))
        + list((ROOT / "src").rglob("*.py"))
        + [ROOT / "CHANGELOG.md", ROOT / "CONTRIBUTING.md"]
    ):
        lowered = path.read_text(encoding="utf-8").lower()
        for word in banned:
            assert word not in lowered, (path, word)
