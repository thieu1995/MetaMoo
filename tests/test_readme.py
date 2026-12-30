"""Run each Python block from the introductory guides in isolation."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDES = [
    ROOT / "README.md",
    ROOT / "examples/README.md",
    *sorted((ROOT / "docs").glob("*.md")),
    ROOT / "docs/methods/index.md",
]


def snippets():
    for path in GUIDES:
        blocks = re.findall(r"```python\n(.*?)\n```", path.read_text(encoding="utf8"), re.S)
        for number, source in enumerate(blocks, 1):
            yield pytest.param(path, source, id=f"{path.relative_to(ROOT)}-{number}")


@pytest.mark.parametrize("path,source", list(snippets()))
def test_guide_example(path, source, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # The examples guide also demonstrates imports from a local checkout.
    monkeypatch.syspath_prepend(str(ROOT))
    exec(compile(source, str(path), "exec"), {})
    for filename in re.findall(r'save_file_path=["\']([^"\']+\.png)["\']', source):
        assert (tmp_path / filename).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
