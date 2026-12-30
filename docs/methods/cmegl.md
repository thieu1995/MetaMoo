# CMEGL

**Use a global helper and a variable-size local auxiliary population.** The global task ignores constraints until dispersion stabilizes over `window` epochs. The local task retains designs with violation at most the previous main offspring's mean positive violation. The main task selects helper transfers before its own offspring.

## Example

Run `python examples/algorithms/exam_cmegl.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import CMEGL, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Set a small window for this demo. Inspect model.stopped to see if the global helper stopped
    # generating trials.
    model = CMEGL(epoch=8, pop_size=16, seed=42, window=3)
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

[K. Qiao, J. Liang, Z. Liu, K. Yu, C. Yue, and B. Qu, Evolutionary multitasking with global and local auxiliary tasks for constrained multi-objective optimization, IEEE/CAA Journal of Automatica Sinica, 2023, 10(10): 1951-1964](https://doi.org/10.1109/JAS.2023.123336).

The global and local auxiliary tasks implement the transfer structure of Qiao et al. In the supplied small-local-population branch the fitness permutation is applied twice. We order scores and designs together once and skip mating for empty or singleton local populations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/cmegl.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_cmegl.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_cmegl.py) · [Catalogue](index.md)
