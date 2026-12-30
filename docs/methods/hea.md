# HEA

**Hyper-dominance degree with direction coverage.** The smallest ratio of improvement to deterioration across competitors drives mating. Raise `max_threshold` to tighten the survivor filter over time. The objective ranges follow the surviving solutions.

## Example

Run `python examples/algorithms/exam_hea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import HEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=4)

    # Use four objectives to see the effect of filtering. A zero threshold keeps weak trade-offs
    # throughout the run.
    model = HEA(epoch=5, pop_size=24, seed=42, max_threshold=0.05)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # DTLZ2 has a unit-sphere front. A smaller radial gap means closer convergence.
    radii = np.linalg.norm([a.objectives for a in front], axis=1)
    print("Mean radial gap", np.mean(np.abs(radii - 1)))
    print("One objective vector", front[0].objectives)
```

## Reference and implementation review

[Z. Liu, F. Han, Q. Ling, H. Han, and J. Jiang, A many-objective optimization evolutionary algorithm based on hyper-dominance degree, Swarm and Evolutionary Computation, 2023, 83: 101411](https://doi.org/10.1016/j.swevo.2023.101411).

The comparison ratio, rising threshold and angular coverage follow Liu et al. The supplied fill loop can reuse a selected index or exhaust all degrees. We mask covered indices and backfill by degree from the previous pool. Equal points are handled explicitly and constraints take precedence.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/hea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_hea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_hea.py) · [Catalogue](index.md)
