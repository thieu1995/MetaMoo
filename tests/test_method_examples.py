"""Every reviewed method has an importable example and repeatable solve."""

import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
METHODS = sorted(p.stem for p in (ROOT / "docs/methods").glob("*.md") if p.stem != "index")


@pytest.mark.parametrize("method", METHODS)
def test_method(method):
    example = ROOT / f"examples/algorithms/exam_{method}.py"
    assert (ROOT / f"tests/algorithms/test_{method}.py").is_file()
    assert f"({method}.md)" in (ROOT / "docs/methods/index.md").read_text()
    problem, model = runpy.run_path(str(example))["build"]()
    model.solve(problem)
    assert model.nfe_counter > 0
    assert len(model.best_front) > 0
    count = model.nfe_counter
    x = model.pop.get_solutions()
    f = model.pop.get_objectives()
    assert np.isfinite(x).all() and np.isfinite(f).all()
    model.solve(problem)
    assert count == model.nfe_counter
    np.testing.assert_allclose(model.pop.get_solutions(), x, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.pop.get_objectives(), f, rtol=1e-12, atol=1e-12)
