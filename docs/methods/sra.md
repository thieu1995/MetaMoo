# SRA

**Stochastically rank solutions by additive epsilon and shift-based density.** At each adjacent comparison a probability `pc` chooses the convergence indicator. When `pc=None`, each epoch draws the probability uniformly between 0.4 and 0.6. The ranking stops after a sweep without swaps or N passes. Use comparable objective scales for raw epsilon differences.

## Example

Run `python examples/algorithms/exam_sra.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import SRA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=4)

    # The solver randomly chooses between convergence and density at each ranking comparison.
    model = SRA(epoch=5, pop_size=24, seed=42)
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

[B. Li, K. Tang, J. Li, and X. Yao, Stochastic ranking algorithm for many-objective optimization based on multiple indicators, IEEE Transactions on Evolutionary Computation, 2016, 20(6): 924-938](https://doi.org/10.1109/TEVC.2016.2549267).

Equation 5 explicitly restricts shifted distances to preceding indices, matching the triangular MATLAB loop. The first point therefore has infinite predecessor distance. We compute the additive indicator in the log domain to avoid overflow and preserve the raw scale. This is the baseline SRA, without the paper’s optional direction-based archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/sra.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_sra.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_sra.py) · [Catalogue](index.md)
