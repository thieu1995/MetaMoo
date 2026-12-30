# SMEA

**Learn neighbourhoods in decision space with a self-organizing map.** `neighbors` controls local differential mating. `rate` sets the initial learning rate. Each accepted decision trains a map with one fewer latent dimensions than objectives. The last front is thinned by nearest-neighbour spacing or hypervolume contribution.

## Example

Run `python examples/algorithms/exam_smea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SMEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # x[i] is the fraction of orders sent by express delivery on route i.
    # Each route has the same volume but a different price and delay premium.
    price = np.array([0.3, 0.9, 0.6, 0.5, 0.7, 0.4])
    delay = np.array([0.8, 0.4, 0.9, 0.3, 0.6, 0.5])

    def objectives(x):
        # Minimize both extra spending and the delay left on standard shipments.
        return price @ x / price.sum(), delay @ (1 - x) / delay.sum()

    problem = Problem(FloatVar([0.0] * 6, [1.0] * 6, name="express"), objectives=objectives)

    # Use a small neighbourhood for local variation. Each epoch makes one trial per map node and
    # immediately updates survivors.
    model = SMEA(epoch=5, pop_size=24, seed=42, neighbors=4, rate=0.7)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Apply a budget after the search. Among affordable plans, keep the shortest delay.
    affordable = [a for a in front if a.objectives[0] <= 0.45]
    if affordable:
        plan = min(affordable, key=lambda a: a.objectives[1])
        print("Express fractions by route", plan.solution.round(2))
        print("Cost and delay as fractions of the respective maxima", plan.objectives)
    else:
        print("Lowest cost fraction found", min(a.objectives[0] for a in front))
```

## Reference and implementation review

[H. Zhang, A. Zhou, S. Song, Q. Zhang, X. Gao, and J. Zhang, A self- organizing multiobjective evolutionary algorithm, IEEE Transactions on Evolutionary Computation, 2016, 20(5): 792-806](https://doi.org/10.1109/TEVC.2016.2521868).

Zhang et al. learn mating relationships on a latent grid. The supplied code changes the population size to fit a regular lattice. We generate an exact-size subset of the lattice, enforce one-to-one association and update using newly admitted designs. When all points are nondominated, we use the shared SMS-EMOA deletion rule with a scale-aware reference.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/smea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_smea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_smea.py) · [Catalogue](index.md)
