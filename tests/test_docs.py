"""Keep the user-facing examples executable against an installed package."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", ["README.md", "docs/api.md"])
def test_document_examples(path):
    examples = re.findall(
        r"```python\n(.*?)```", (ROOT / path).read_text(encoding="utf-8"), re.DOTALL
    )
    assert examples
    namespace = {}
    for snippet in examples:
        exec(compile(snippet, path, "exec"), namespace)
