# Development

From the repository root in a virtual environment, run the following commands.

```bash
python -m pip install -e ".[test]" ruff build twine
ruff check metamoo examples tests benchmarks
python -m pytest -q --cov=metamoo
python -m build
python -m twine check --strict dist/*
```

The test suite executes every `examples/**/exam_*.py` without a display. For manual interaction run `python examples/exam_imopso.py --gui` with Tk installed. Select rows on either heatmap and confirm once per epoch. Install `.[engineering]` for `get_complex_problem()`. The speed reducer example exposes raw objectives and does not enforce engineering constraints.

## Add an optimizer

Subclass `Optimizer`, set `epoch` and `pop_size`, and implement `evolve(epoch)`. The base class initializes the population, calls the evolution hooks, computes fronts, records history and finalizes. Use `self.generator` for random draws and `self.make_agent(solution)` to repair and evaluate. Initialize per-run state in `post_initialization_hook`. For genetic variants reuse `GeneticOptimizer.offspring`. Export the class in `metamoo/__init__.py`, add a deterministic example and extend the shared optimizer tests.

## Review a method

Add the class to the [catalogue](methods/index.md). Link the primary paper and explain any changes to the equations, operators, budgets or assumptions. Include an annotated `examples/algorithms/exam_<module>.py` with a `build()` function returning the problem and a seeded solver. Keep its code block in sync with the method page. Add a focused test under `tests/algorithms` and run `python -m pytest -q tests/test_method_examples.py tests/test_examples.py` for integration checks.

## Release

Update the version in `metamoo/__init__.py` and the ChangeLog. Verify the CI matrix and inspect both distributions. A matching `vX.Y.Z` tag runs [release.yml](https://github.com/thieu1995/MetaMoo/blob/main/.github/workflows/release.yml). The build feeds separate GitHub and PyPI jobs. PyPI uses [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) for the workflow in the `pypi` environment. If authorization is configured after the first attempt, rerun only the failed job for the original tag.

## Documentation

Use Python 3.12 for the documentation tools. Run `python -m pip install -r docs/requirements.txt` followed by `mkdocs build --strict` or `mkdocs serve`. The CI and Read the Docs builds share the same configuration.
