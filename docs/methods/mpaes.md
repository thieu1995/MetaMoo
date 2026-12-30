# M-PAES

**Combine local Pareto archived evolution strategies with repeated recombination.** `moves` and `failures` bound the work of each local search. `trials` bounds recombination attempts per population slot. `divisions` sets the archive grid resolution. The number of evaluations varies with early stopping and rejected trials.

## Example

```python
from metamoo import MPAES
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MPAES(epoch=3, pop_size=10, seed=42, moves=3, trials=4, failures=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[J. D. Knowles and D. W. Corne, M-PAES: A memetic algorithm for multiobjective optimization, Proceedings of the IEEE Congress on Evolutionary Computation, 2000, 325-332](https://doi.org/10.1109/CEC.2000.870313).

Figures 1 and 2 combine a local history, a global archive and crowding tests. The MATLAB archive test uses non-strict inequalities in both directions and can miss dominance on tied coordinates. We use Pareto dominance with deduplication and recompute grid occupancies for the final archive tournament. Local moves use the configured MetaMoo mutator, which defaults to polynomial mutation on continuous problems.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mpaes.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mpaes.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mpaes.py) · [Catalogue](index.md)
