# 🧪 Testing MetaMoo

These tests check the behavior of the optimizers, the problem interface and the examples users run. They include small deterministic problems so a failure can be reproduced without downloads or external services.

## Run from a checkout

Use a virtual environment. From the repository root run

```bash
python -m pip install -e ".[test]"
python -m pytest -q -W error
```

To work on a single method, run its focused tests first, then its example. For NSGA-II use

```bash
python -m pytest -q tests/algorithms/test_nsga2.py
python -m pytest -q tests/test_method_examples.py -k nsga2
python -m pytest -q tests/test_applications.py
```

## What to test

| Area | Checks | Files |
| --- | --- | --- |
| Problem definition | Bounds, encoding, repair, validation and dominance | [Core](test_core.py), [batch evaluation](test_batch.py) |
| Shared optimizer behavior | Repeated calls to `solve`, changed seeds, objective directions, front membership and history | [Optimizers](test_optimizers.py) |
| Each method | Its distinguishing rule, state updates and boundary cases | [Method tests](algorithms), [variants](test_variants.py) |
| Decision support | Selection under preferences, integer decoding, ranking and plots | [Applications](test_applications.py), [ranking](test_mcdm.py), [plots](test_plots.py) |
| User guides | Runnable code blocks, catalogue coverage, code matching the script and reproducible solutions | [Guides](test_readme.py), [catalogue](test_method_examples.py) |
| Examples | Run every `exam_*.py` entry point with the noninteractive Matplotlib backend | [Scripts](test_examples.py) |

## Reuse a problem

The [shared fixtures](algorithms/conftest.py) supply two inputs for testing algorithm behavior. Request `capacity_problem` for 30 continuous decisions with two costs. For three or more objectives, request `make_service_problem` and call `make_service_problem(services=4, queues=3)` to get 12 decisions and five objectives. Create a custom `Problem` when a test depends on specific constraints, variable types or front geometry.

## Adding a method

1. In `tests/algorithms/test_<module>.py`, build a small input with a known outcome. For example, give a selector tied candidates and check which survive. Include a failure case for invalid settings when applicable.
2. Use an explicit seed for stochastic tests. Check invariants such as feasibility, archive size, valid masks and evaluation counts. For floating point outputs, state a tolerance appropriate to the quantity.
3. Add an annotated `examples/algorithms/exam_<module>.py` with a `build()` function and a matching [catalogue](../docs/methods/index.md) page. Update the README with `python scripts/update_optimizer_table.py`. The integration test runs the same configuration twice and checks the front, decisions, objectives and evaluation count.
4. Run the full suite before merging. The [CI workflow](../.github/workflows/ci.yml) covers Python 3.8 through 3.14 on Linux and Python 3.9 and 3.10 on Apple Silicon. It treats warnings as errors and builds the documentation in strict mode. See the [development guide](../docs/development.md) for the local checks.
