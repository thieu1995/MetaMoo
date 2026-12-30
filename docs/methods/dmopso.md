# dMOPSO

**Decompose by PBI and restart stagnant particles using Gaussian samples.** Each personal memory optimizes one direction. `max_age` counts unsuccessful steps before a restart. `leaders` stores the full set of representatives. `best_front` exposes its nondominated subset.

## Example

Run `python examples/algorithms/exam_dmopso.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import DMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Restart particles after two consecutive steps without a personal improvement.
    model = DMOPSO(epoch=5, pop_size=24, seed=42, max_age=2)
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

[S. Z. Martinez and C. A. Coello Coello, A multi-objective particle swarm optimizer based on decomposition, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2011, 69-76](https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p69.pdf).

Equation 5 of the GECCO paper really does center the normal distribution on half the difference of the two positions. We keep this unusual convention. MATLAB omits the shuffle in step 2 and leaves stale personal memory at restarts. We shuffle guides and clear velocity, age and memory on restart. Like the snapshot, we update the ideal point in batches, and allocate each candidate index to at most one direction.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/dmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_dmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_dmopso.py) · [Catalogue](index.md)
