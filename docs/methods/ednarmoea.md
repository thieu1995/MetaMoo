# EDN-ARMOEA

**Select expensive evaluations using dropout uncertainty and adaptive reference coverage.** For real-valued unconstrained problems, each epoch runs `inner` surrogate generations and evaluates up to `batch` cluster representatives. `initial` defaults to 11 times the decision dimension minus one. Increase `draws` for less noisy estimates or `steps` for longer training.

## Example

Run `python examples/algorithms/exam_ednarmoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import EDNARMOEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use 30 initial evaluations and at most 3 more per epoch. The short inner search and training
    # schedule keep this demo quick.
    model = EDNARMOEA(epoch=3, pop_size=24, seed=42, initial=30, batch=3, inner=3, steps=12, draws=10)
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

[D. Guo, X. Wang, K. Gao, Y. Jin, J. Ding, and T. Chai. Evolutionary optimization of high-dimensional multiobjective and many-objective expensive problems assisted by a dropout neural network. IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2022, 52(4): 2084-2097](https://doi.org/10.1109/TSMC.2020.3044418).

The paper couples a dropout model with adaptive model management. The supplied code calls the uncertainty MSE but returns a standard deviation. This implementation uses the latter, retains input and hidden dropout, ReLU and tanh, and switches between uncertainty and distance to the origin using the drop in coverage. It uses Adam and shorter configurable training runs, keeps costs in consistent coordinates across updates and excludes already sampled points. Only real observations enter the result archive.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ednarmoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ednarmoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ednarmoea.py) · [Catalogue](index.md)
