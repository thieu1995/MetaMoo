# MaOEA-IGD

**Estimate extreme points and assign survivors to an IGD reference plane.** `dnpe` is the number of preliminary generations per objective. Each search starts from the initial population. The main search starts afresh and consumes `epoch` generations. With M objectives and N individuals, budget N × (2 + M × dnpe + epoch) evaluations.

## Example

Run `python examples/algorithms/exam_maoeaigd.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import MaOEAIGD
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Two preliminary generations per objective keep this example short. Increase dnpe to refine the
    # estimated extremes before the main search.
    model = MaOEAIGD(epoch=5, pop_size=24, seed=42, dnpe=2)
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

[Y. Sun, G. G. Yen, and Z. Yi, IGD indicator-based evolutionary algorithm for many-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2019, 23(2): 173-187](https://arxiv.org/abs/1802.08792).

The supplied code pools the extreme searches and disables its exact assignment branch. Following Algorithms 3 and 6, MetaMoo optimizes each extreme separately and uses SciPy's minimum-cost linear assignment on a uniform sample of targets. Equal costs remain eligible so rounding cannot shrink the population. The proximity distances assume objectives with a meaningful zero, as in the paper.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/maoeaigd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_maoeaigd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_maoeaigd.py) · [Catalogue](index.md)
