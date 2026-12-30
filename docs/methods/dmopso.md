# dMOPSO

**Decompose by PBI and restart stagnant particles using Gaussian samples.** Each personal memory optimizes one direction. `max_age` counts unsuccessful steps before a restart. `leaders` stores the full set of representatives. `best_front` exposes its nondominated subset.

## Example

```python
from metamoo import DMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = DMOPSO(epoch=5, pop_size=24, seed=42, max_age=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[S. Z. Martinez and C. A. Coello Coello, A multi-objective particle swarm optimizer based on decomposition, Proceedings of the Annual Conference on Genetic and Evolutionary Computation, 2011, 69-76](https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p69.pdf).

Equation 5 of the GECCO paper really does center the normal distribution on half the difference of the two positions. We keep this unusual convention. MATLAB omits the shuffle in step 2 and leaves stale personal memory at restarts. We shuffle guides and clear velocity, age and memory on restart. Like the snapshot, we update the ideal point in batches, and allocate each candidate index to at most one direction.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/dmopso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_dmopso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_dmopso.py) · [Catalogue](index.md)
