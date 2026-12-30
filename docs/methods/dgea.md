# DGEA

**Generate offspring by adaptive directional sampling.** `references` caps the number of search directions. `survival` selects the output population using `rvea`, `nsga2`, `ibea` or `spea2`. An independent working population supplies the next generation of directions.

## Example

Run `python examples/algorithms/exam_dgea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import DGEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Two initial samples cost 2 × pop_size evaluations. Each active direction generates at least
    # ten offspring per generation.
    model = DGEA(epoch=5, pop_size=24, seed=42, references=4, survival="rvea")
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

[C. He, R. Cheng, and D. Yazdani, Adaptive offspring generation for evolutionary large-scale multiobjective optimization, IEEE Transactions on System, Man, and Cybernetics: Systems, 2022, 52(2): 786-798](https://doi.org/10.1109/TSMC.2020.3003926).

The source separates the working population from the returned archive and adapts Gaussian width using the projection of first-front points. Its unit-vector calculation can divide by zero if a direction ends at the starting point. Here zero vectors leave polynomial mutation active, and a singleton front has zero projected spread.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/dgea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_dgea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_dgea.py) · [Catalogue](index.md)
