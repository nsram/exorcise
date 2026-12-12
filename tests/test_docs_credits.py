"""The documentation keeps its credits, original names and caveats."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "docs/api.md", "docs/methods.md", "docs/migration.md"]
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


@pytest.mark.parametrize("path", ["README.md", "docs/methods.md"])
def test_original_names_and_sources(path):
    t = text(path)
    for name in ORIGINAL_NAMES:
        assert re.search(rf"\b{name}\b", t), (path, name)
    for source in ("SWEED.PAS", "IWEED.PAS", "BETA.PAS", "ALPHA.PAS", "REKEY.PAS", "ITOTAL.PAS"):
        assert source in t, (path, source)
    assert "N. Sriram" in t
    assert "National University of Singapore" in t
    assert "Department of Social Work and Psychology" in t


def test_readme_caveats():
    t = text("README.md")
    assert "no combined score" in t.lower()
    assert "Distressed or lonely respondents may genuinely answer" in t
    assert "ACER Snapshots issue 20" in t
    assert "OECD (2019)" in t and "OECD (2022)" in t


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
