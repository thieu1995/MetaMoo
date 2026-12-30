# LCSA

**Alternate decision-space evolution with a search over linear combinations of the population.** Use `base` to choose `nsga2`, `nsga3` or `smpso`. After `interval` ordinary generations the solver freezes the current N decisions and optimizes N coefficients in [−10, 10]. Each such block adds N × (1 + `inner`) full evaluations. `inner` defaults to 30.

## Example

Run `python examples/algorithms/exam_lcsa.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import LCSA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Try interval=2 so the short example runs two coefficient searches. Keep the population smaller
    # than the 30 original variables.
    model = LCSA(epoch=4, pop_size=12, seed=42, base="nsga2", interval=2, inner=2)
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

[H. Zille, Large-scale Multi-objective Optimisation: New Approaches and a Classification of the State-of-the-Art, PhD Thesis, Otto von Guericke University Magdeburg, 2019](https://doi.org/10.25673/32063).

Zille describes a linear combination search. The supplied code implements separate branches for SMPSO and both NSGA variants. Python reuses the MetaMoo solvers in both spaces with a fixed basis per block. It counts a complete interval of ordinary generations before the first block, restores the original decision vectors at exchange and keeps swarm velocity state separate.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/lcsa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_lcsa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_lcsa.py) · [Catalogue](index.md)
