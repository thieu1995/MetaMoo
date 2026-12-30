# CMOCSO

**Share offspring between a constrained competitive swarm and a cooperative genetic population.** The competitive swarm uses an adaptive violation tolerance. The cooperative population learns from objective scores alone. `best_front` retains feasible nondominated solutions. Until feasibility is reached, it returns the least-violating front. Both populations produce offspring each epoch.

## Example

Run `python examples/algorithms/exam_cmocso.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CMOCSO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Both swarms create trials, so one epoch may use twice the population size in evaluations.
    model = CMOCSO(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # A constraint is satisfied at or below zero. Never assume a short run found feasibility.
    feasible = [a for a in front if a.cv == 0]
    if feasible:
        choice = min(feasible, key=lambda a: a.objectives[0])
        print("Feasible trade-offs", len(feasible))
        print("Lowest first objective among them", choice.objectives)
        print("Decision vector", choice.solution)
    else:
        print("Smallest total violation", min(a.cv for a in front))
```

## Reference and implementation review

[F. Ming, W. Gong, D. Li, L. Wang, and L. Gao, A competitive and cooperative swarm optimizer for constrained multi-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2022](https://doi.org/10.1109/TEVC.2022.3199775).

The paper describes competitive acceleration and mutual learning. The adaptive epsilon rule, shared random sign for acceleration and crossover-based cooperative updates follow the MATLAB operators. We use epoch progress for the schedule, preserve velocities by survivor identity and give new genetic candidates zero velocity. The snapshot can return an empty population before finding feasibility. MetaMoo keeps the competitive population available in this case.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmocso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmocso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmocso.py) · [Catalogue](index.md)
