# GPSO-M

**Refine weighted sub-swarm guides with bounded gradient steps.** Use continuous variables. `pop_size` is the number of scalarizations. Each has `swarm_size` particles and a guide with up to `steps` local updates. Each finite difference probe counts as a real evaluation, so start with a small number of directions.

## Example

Run `python examples/algorithms/exam_gpsom.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import GPSOM, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Each weight gets five particles. Two local steps per guide require extra gradient probes.
    model = GPSOM(epoch=3, pop_size=6, seed=42, swarm_size=5, steps=2)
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

[M. M. Noel, A new gradient based particle swarm optimization algorithm for accurate computation of global minimum, Applied Soft Computing, 2012, 12: 353-359](https://doi.org/10.1016/j.asoc.2011.08.037).

Noel’s publication studies a single-objective hybrid. The weighted multiobjective extension and spectral step come from the supplied GPSOM. MATLAB indexes the first swarm when initializing every later guide. Here each group selects from its own first front by weighted cost. We use one-sided differences at bounds and descend total positive violation when infeasible. Zero curvature retains the previous step.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/gpsom.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_gpsom.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_gpsom.py) · [Catalogue](index.md)
