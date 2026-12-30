# CMOCSO

**Share offspring between a constrained competitive swarm and a cooperative genetic population.** The competitive swarm uses an adaptive violation tolerance. The cooperative population learns from objective scores alone. `best_front` retains feasible nondominated solutions. Until feasibility is reached, it returns the least-violating front. Both populations produce offspring each epoch.

## Example

```python
from metamoo import CMOCSO, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )
    model = CMOCSO(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[F. Ming, W. Gong, D. Li, L. Wang, and L. Gao, A competitive and cooperative swarm optimizer for constrained multi-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2022](https://doi.org/10.1109/TEVC.2022.3199775).

The paper describes competitive acceleration and mutual learning. The adaptive epsilon rule, shared random sign for acceleration and crossover-based cooperative updates follow the MATLAB operators. We use epoch progress for the schedule, preserve velocities by survivor identity and give new genetic candidates zero velocity. The snapshot can return an empty population before finding feasibility. MetaMoo keeps the competitive population available in this case.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmocso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmocso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmocso.py) · [Catalogue](index.md)
