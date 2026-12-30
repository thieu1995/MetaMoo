# GLMO

**Grouped and linked polynomial mutation.** Use `base` to choose NSGA-II, NSGA-III or SMPSO. Variables are grouped by position, value or a new random order per candidate. One group receives a shared mutation quantile.

## Example

Run `python examples/algorithms/exam_glmo.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import GLMO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Group the 30 ZDT1 variables into six blocks of similar values. Switch base to 'smpso' to
    # mutate particles.
    model = GLMO(epoch=5, pop_size=24, seed=42, base="nsga2", groups=6, grouping="ordered")
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Inspect a trade-off near f1 = 0.5. The analytical ZDT1 front gives the target f2.
    point = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    f1, f2 = point.objectives
    print("Objectives", point.objectives)
    print("Gap above the ZDT1 curve", f2 - (1 - f1**0.5))
```

## Reference and implementation review

[H. Zille, Large-scale Multi-objective Optimisation: New Approaches and a Classification of the State-of-the-Art, PhD thesis, Otto von Guericke University Magdeburg, 2019](https://doi.org/10.25673/32063).

The [grouping paper](https://ieeexplore.ieee.org/document/7850214) and thesis describe a mutation operator, so this independent implementation installs it on MetaMoo engines. The supplied variant places the entire remainder in the last group. Here balanced groups differ in size by at most one and the count is capped by dimension.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/glmo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_glmo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_glmo.py) · [Catalogue](index.md)
