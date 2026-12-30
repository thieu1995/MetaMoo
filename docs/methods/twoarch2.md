# Two_Arch2

**Couple an indicator archive with a Pareto archive spread by fractional distances.** `capacity` bounds the convergence archive and defaults to `pop_size`. The diversity archive retains the extrema, then adds farthest points with exponent `p` (default 1/M). Each epoch evaluates N crossover offspring and N independent mutations. `best_front` represents diversity.

## Example

Run `python examples/algorithms/exam_twoarch2.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import TwoArch2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=5)

    # Keep 18 convergence candidates. The diversity archive has its own population-size limit.
    model = TwoArch2(epoch=5, pop_size=24, seed=42, capacity=18)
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

[H. Wang, L. Jiao, and X. Yao, Two_Arch2: An improved two-archive algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2015, 19(4): 524-541](https://doi.org/10.1109/TEVC.2014.2350987).

The paper separates convergence and diversity into two archives. The MATLAB convergence update normalizes contributions by destination column at initialization but by deleted row during removal. We retain column normalization throughout. Fractional distance comparisons omit the monotone final root. We generate exactly N children per operator, including for odd N.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/twoarch2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_twoarch2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_twoarch2.py) · [Catalogue](index.md)
