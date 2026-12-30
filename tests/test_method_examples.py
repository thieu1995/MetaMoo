"""Every reviewed method has an importable example and repeatable solve."""

import inspect
import re
import runpy
from pathlib import Path

import numpy as np
import pytest

import metamoo

ROOT = Path(__file__).resolve().parents[1]
METHODS = sorted(p.stem for p in (ROOT / "docs/methods").glob("*.md") if p.stem != "index")


def test_catalogue_includes_all_public_optimizers():
    public = {
        name: cls
        for name, cls in vars(metamoo).items()
        if not name.startswith("_")
        and inspect.isclass(cls)
        and issubclass(cls, metamoo.Optimizer)
        and not inspect.isabstract(cls)
    }
    catalogue = (ROOT / "docs/methods/index.md").read_text(encoding="utf8")
    # Core solvers have a family guide. Other methods link to individual pages.
    core = re.findall(r"^\| `(\w+)` \|", catalogue, re.M)
    linked = re.findall(r"\[`(\w+)`\]\(\w+\.md\)", catalogue)
    assert sorted(core + linked) == sorted(public)
    # Count a class with two import names only once.
    count = len(set(public.values()))
    assert f"{count} distinct optimizer classes" in catalogue
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    table = readme.split("<!-- optimizer-table:start -->", 1)[1].split("<!-- optimizer-table:end -->", 1)[0]
    imports = re.findall(r"^\| \[.+?\]\(https://.+?\) \| `(\w+)` \|", table, re.M)
    assert sorted(imports) == sorted(public)
    assert f"{count} optimizer classes" in readme
    assert f"{len(public)} import names" in readme
    assert f"{count} optimizer classes" in (ROOT / "docs/README.md").read_text(encoding="utf8")


def test_readme_table_is_in_sync_with_method_guides():
    generator = runpy.run_path(str(ROOT / "scripts/update_optimizer_table.py"))
    assert generator["render"]() == (ROOT / "README.md").read_text(encoding="utf8")


def test_catalogue_exports_and_links():
    catalogue = (ROOT / "docs/methods/index.md").read_text(encoding="utf8")
    rows = re.findall(r"\[`(\w+)`\]\((\w+)\.md\)", catalogue)
    assert sorted(module for _, module in rows) == METHODS
    for name, module in rows:
        assert issubclass(getattr(metamoo, name), metamoo.Optimizer)
        page = (ROOT / f"docs/methods/{module}.md").read_text(encoding="utf8")
        for folder, prefix in [("metamoo", ""), ("examples", "exam_"), ("tests", "test_")]:
            path = f"{folder}/algorithms/{prefix}{module}.py"
            assert (ROOT / path).is_file()
            assert f"/{path})" in page


@pytest.mark.parametrize("method", METHODS)
def test_method(method):
    example = ROOT / f"examples/algorithms/exam_{method}.py"
    assert (ROOT / f"tests/algorithms/test_{method}.py").is_file()
    assert f"({method}.md)" in (ROOT / "docs/methods/index.md").read_text()
    source = example.read_text()
    page = (ROOT / f"docs/methods/{method}.md").read_text()
    assert f"python examples/algorithms/exam_{method}.py" in source
    assert source.split('"""', 2)[-1].strip() == page.split("```python\n", 1)[1].split("\n```", 1)[0]
    problem, model = runpy.run_path(str(example))["build"]()
    model.solve(problem)
    assert model.nfe_counter > 0
    assert len(model.best_front) > 0
    front = np.array([a.objectives for a in model.best_front])
    assert np.isfinite(front).all()
    count = model.nfe_counter
    x = model.pop.get_solutions()
    f = model.pop.get_objectives()
    assert np.isfinite(x).all() and np.isfinite(f).all()
    model.solve(problem)
    assert count == model.nfe_counter
    np.testing.assert_allclose([a.objectives for a in model.best_front], front, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.pop.get_solutions(), x, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.pop.get_objectives(), f, rtol=1e-12, atol=1e-12)
