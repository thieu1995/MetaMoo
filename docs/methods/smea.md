# SMEA

**Learn neighbourhoods in decision space with a self-organizing map.** `neighbors` controls local differential mating. `rate` sets the initial learning rate. Each accepted decision trains a map with one fewer latent dimensions than objectives. The last front is thinned by nearest-neighbour spacing or hypervolume contribution.

## Example

Run `python examples/algorithms/exam_smea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import SMEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use a small neighbourhood for local variation. Each epoch makes one trial per map node and
    # immediately updates survivors.
    model = SMEA(epoch=5, pop_size=24, seed=42, neighbors=4, rate=0.7)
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

[H. Zhang, A. Zhou, S. Song, Q. Zhang, X. Gao, and J. Zhang, A self- organizing multiobjective evolutionary algorithm, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 792-806](https://doi.org/10.1109/TEVC.2016.2521868).

Zhang et al. learn mating relationships on a latent grid. The supplied code changes the population size to fit a regular lattice. We generate an exact-size subset of the lattice, enforce one-to-one association and update using newly admitted designs. When all points are nondominated, we use the shared SMS-EMOA deletion rule with a scale-aware reference.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/smea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_smea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_smea.py) · [Catalogue](index.md)
