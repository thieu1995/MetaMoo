# M-PAES

**Combine local Pareto archived evolution strategies with repeated recombination.** `moves` and `failures` bound the work of each local search. `trials` bounds recombination attempts per population slot. `divisions` sets the archive grid resolution. The number of evaluations varies with early stopping and rejected trials.

## Example

Run `python examples/algorithms/exam_mpaes.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MPAES
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Stop each local search after three moves or two failures. Try at most four recombinations.
    model = MPAES(epoch=3, pop_size=10, seed=42, moves=3, trials=4, failures=2)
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

[J. D. Knowles and D. W. Corne, M-PAES: A memetic algorithm for multiobjective optimization, Proceedings of the IEEE Congress on Evolutionary Computation, 2000, 325-332](https://doi.org/10.1109/CEC.2000.870313).

Figures 1 and 2 combine a local history, a global archive and crowding tests. The MATLAB archive test uses non-strict inequalities in both directions and can miss dominance on tied coordinates. We use Pareto dominance with deduplication and recompute grid occupancies for the final archive tournament. Local moves use the configured MetaMoo mutator, which defaults to polynomial mutation on continuous problems.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mpaes.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mpaes.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mpaes.py) · [Catalogue](index.md)
