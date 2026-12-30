# PPS

**Push without constraints, then pull toward feasibility.** This is PPS-MOEA/D. Track `stage` and `epsilon` in a callback. During push the scalar objectives alone decide replacements. A small relative change in ideal and nadir over `window` updates starts pull. Its initial relaxation equals the largest current constraint violation. The tolerance shrinks geometrically when fewer than 95% are feasible and follows a quadratic schedule otherwise. At `cutoff` (fraction of epochs, default 0.9), strict feasibility takes priority. The external archive holds only feasible points. If none exist, `best_front` reports the least-violating population front.

## Example

Run `python examples/algorithms/exam_pps.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import PPS, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Minimize distance to zero and one. The limits require sum(x) <= 1.8 and x[0]+x[1] >= 0.6.
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )

    # Use a four-step progress window. The cutoff reserves the final part for feasibility.
    model = PPS(epoch=16, pop_size=24, seed=42, window=4, cutoff=0.8)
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

[Z. Fan, W. Li, X. Cai, H. Li, C. Wei, Q. Zhang, K. Deb, and E. Goodman, Push and pull search for solving constrained multi-objective optimization problems, Swarm and Evolutionary Computation, 2019, 44(2): 665-679](https://imagelab.stu.edu.cn/upload/files/2.pps.pdf).

Fan et al. use a change threshold of 0.001 and decay rate 0.1 in the paper. The supplied MATLAB file uses 0.1 and 0.05 respectively. It can stay in push after the cutoff if the threshold was never reached. We use the published threshold and decay by default, retain a fractional cutoff for different budgets, and force pull by the cutoff. Magnitudes in the change denominator handle negative costs.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/pps.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_pps.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_pps.py) · [Catalogue](index.md)
