# S-NSGA-II

**Sample sparse stripes and vary values separately from zero patterns.** Use continuous decision variables whose intervals include zero. `sparsity` gives the endpoints of the initial zero fraction. S-SBX exchanges mismatched support entries between siblings. S-PM perturbs nonzero values and occasionally changes the target zero fraction.

## Example

Run `python examples/algorithms/exam_snsga2.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import SNSGA2, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Two halls each have 51 candidate sensors. The first few locations in each
    # hall have the best coverage. A zero setting leaves a sensor switched off.
    strength = np.geomspace(1.0, 0.001, 51)

    def objectives(x):
        halls = x.reshape(2, -1)
        loss = (1 - halls) ** 2 @ strength / strength.sum()
        return x.mean(), loss[0], loss[1]

    n = 2 * len(strength)
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="power"), objectives=objectives)

    # Start with 70% to 95% zeros. The sparse operators evolve both support and active values.
    model = SNSGA2(epoch=5, pop_size=24, seed=42, sparsity=(0.7, 0.95))
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Each hall has a separate coverage loss. Inspect the power needed at active sites.
    plan = min(front, key=lambda a: max(a.objectives))
    halls = plan.solution.reshape(2, -1)
    print("Active sensors per hall", np.count_nonzero(halls, axis=1))
    print("Power and coverage losses", plan.objectives)
```

## Reference and implementation review

[I. Kropp, A. Pouyan Nejadhashemi, and K. Deb, Improved evolutionary operators for sparse large-scale multiobjective optimization problems, IEEE Transactions on Evolutionary Computation, 2023](https://doi.org/10.1109/TEVC.2023.3256183).

The authors identify VSSPS, S-SBX and S-PM. We use contiguous stripes of varying widths, wrapping at the dimension boundary without the snapshot’s gap filling. The MATLAB swap routine indexes scalar bounds by variable positions. We exchange a random fraction of mismatches directly. Sampling is masked before evaluation and a final odd child is handled without changing the budget.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/snsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_snsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_snsga2.py) · [Catalogue](index.md)
