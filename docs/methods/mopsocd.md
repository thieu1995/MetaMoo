# MOPSO-CD

**Use opposite tails of the crowding distribution for guidance and deletion.** `tail` controls the fraction eligible at either end. `mutation_fraction` sets the early portion of the run with decreasing single-coordinate perturbations. Set it to zero to disable mutation.

## Example

Run `python examples/algorithms/exam_mopsocd.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOPSOCD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Leaders come from the least crowded 15%. Deletion samples the most crowded 15%.
    model = MOPSOCD(epoch=5, pop_size=24, seed=42, tail=0.15)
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

[C. R. Raquel and P. C. Naval Jr, An effective use of crowding distance in multiobjective particle swarm optimization, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2005, 257-264](https://gpbib.cs.ucl.ac.uk/gecco2005/docs/p257.pdf).

Section 2 uses top and bottom portions of the crowding order, fixed inertia 0.4 and unit acceleration coefficients. The MATLAB archive matches both tails but uses random acceleration, random inertia and polynomial mutation. The defaults here use the paper’s motion and a shrinking MOPSO mutation window. We follow MATLAB for batch archive updates, recomputing crowding after each removal, and replace personal bests only on strict improvement.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/mopsocd.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_mopsocd.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_mopsocd.py) · [Catalogue](index.md)
