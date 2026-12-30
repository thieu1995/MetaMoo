# MultiObjectiveEGO

**Fit a local achievement scalarization surrogate along successive reference rays.** `directions` controls the number of simplex rays, `steps` the observations per ray, and `alpha` the fitted fraction of nearby designs. Each epoch adds one true evaluation. `initial` defaults to `pop_size`. For a full sweep use at least `directions * steps` epochs.

## Example

Run `python examples/algorithms/exam_multiobjectiveego.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FloatVar, MultiObjectiveEGO, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Visit four rays for two real observations each. Five inner iterations optimize predicted gain.
    model = MultiObjectiveEGO(epoch=8, pop_size=24, seed=42, directions=4, steps=2, inner=5)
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

[R. Hussein, K. Deb, A Generative Kriging Surrogate Model for Constrained and Unconstrained Multi-objective Optimization, in: Proc. Genet. Evol. Comput. Conf. 2016, Denver, 2016, 573-580](https://doi.org/10.1145/2908812.2908866).

The GECCO paper motivates local Kriging and an augmented achievement scalarizing function. In MATLAB the constraint flag can only become true for a single observation, and the residual sign convention conflicts with MetaMoo. We explicitly penalize positive residuals above the worst feasible scalar value and permit a fully infeasible training subset. Distances use the observed ideal as origin. A near repeat triggers maximin infill.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/multiobjectiveego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_multiobjectiveego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_multiobjectiveego.py) · [Catalogue](index.md)
