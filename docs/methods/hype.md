# HypE

**Estimate shared hypervolume for mating and iterative front deletion.** The entire population shares dominated volume for tournament mating. When a front overflows, `k` is the number of excess candidates, and scores change after each deletion. The implementation uses exact 2D slabs and `samples` seeded Monte Carlo sites per estimate for higher dimensions. `ref_point` is expressed in internal minimization costs.

## Example

Run `python examples/algorithms/exam_hype.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import HypE
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Use 1,024 samples for the volume estimator. More samples reduce sampling noise.
    model = HypE(epoch=5, pop_size=24, seed=42, samples=1024)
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

[J. Bader and E. Zitzler, HypE: An algorithm for fast hypervolume-based many-objective optimization, Evolutionary Computation, 2011, 19(1): 45-76](https://eckartzitzler.ch/img/publications/bz2011a.pdf).

The paper’s order-dependent coefficients agree with the supplied CalHV routine. MATLAB’s initial maximum times 1.2 can exclude all points in a negative objective. The default here adds a range-based margin at initialization and expands it when needed. A supplied reference stays fixed. Sampling is blocked to limit working memory.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/hype.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_hype.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_hype.py) · [Catalogue](index.md)
