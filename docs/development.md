# Development

From the repository root in a virtual environment, run the following commands.

```bash
python -m pip install -e ".[test]" ruff build twine
ruff check metamoo examples tests scripts
python scripts/update_optimizer_table.py --check
python -m pytest -q -W error --cov=metamoo
python -m build
python -m twine check --strict dist/*
```

The test suite executes every `examples/**/exam_*.py` without a display. See the [test guide](https://github.com/thieu1995/MetaMoo/blob/main/tests/README.md) for details. For manual interaction run `python examples/exam_imopso.py --gui` with Tk installed. Select rows on either heatmap and confirm once per epoch.

## Add an optimizer

Subclass `Optimizer`, set `epoch` and `pop_size`, and implement `evolve(epoch)`. The base class initializes the population, calls the evolution hooks, computes fronts, records history and finalizes. Use `self.generator` for random draws and `self.make_agent(solution)` to repair and evaluate. Initialize per-run state in `post_initialization_hook`. For genetic variants reuse `GeneticOptimizer.offspring`. Export the class in `metamoo/__init__.py`, add a deterministic example and extend the shared optimizer tests.

## Review a method

Add the class to the [catalogue](methods/index.md). Run `python scripts/update_optimizer_table.py` to refresh the README from that page. Link the primary paper and explain any changes to the equations, operators, budgets or assumptions. Include an annotated `examples/algorithms/exam_<module>.py` with a `build()` function returning the problem and a seeded solver. Keep its code block in sync with the method page. Add a focused test under `tests/algorithms` and run `python -m pytest -q tests/test_method_examples.py tests/test_examples.py` for integration checks.

## Numerical compatibility

For products of vectors and matrices, the geometry and surrogate routines use `np.dot` to avoid [spurious floating-point warnings in NumPy on Apple Silicon](https://github.com/numpy/numpy/issues/28687). For batched tensors, check the intended axes explicitly. Test projection distances against an independent calculation. CI treats warnings as errors on Linux and also exercises Python 3.9 and 3.10 on Apple Silicon.

## Release

Update the version in `metamoo/__init__.py` and update `CITATION.cff`, the citation examples in the README and this guide’s [home page](README.md#citing-metamoo), and the ChangeLog. Check the citation with `cffconvert --validate`. Verify the CI matrix and inspect both distributions.

A matching `vX.Y.Z` tag runs [release.yml](https://github.com/thieu1995/MetaMoo/blob/main/.github/workflows/release.yml). GitHub Actions builds the wheel and source distribution once. PyPI accepts them through [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) in the `pypi` environment. The GitHub job then attaches those same files to the release, replacing any earlier files of the same name. If a job fails, fix the cause and rerun only the failed jobs for the original tag to avoid resubmitting an accepted PyPI upload.

## Documentation

Use Python 3.12 for the documentation tools. Run `python -m pip install -r docs/requirements.txt` followed by `mkdocs build --strict` or `mkdocs serve`. The CI and Read the Docs builds share the same configuration.
