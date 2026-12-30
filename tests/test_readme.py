"""Check the standalone Python snippets shown to new users."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SNIPPETS = re.findall(r"```python\n(.*?)\n```", (ROOT / "README.md").read_text(encoding="utf8"), re.S)


@pytest.mark.parametrize("source", SNIPPETS, ids=[f"snippet-{i + 1}" for i in range(len(SNIPPETS))])
def test_readme_example(source, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scope = {}
    exec(compile(source, "README.md", "exec"), scope)
    if "plot_pareto_front" in source:
        assert (tmp_path / "front.png").stat().st_size > 0
        assert (tmp_path / "igd.png").stat().st_size > 0
