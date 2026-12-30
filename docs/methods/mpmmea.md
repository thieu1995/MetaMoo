# MP-MMEA

**Evolve sparse masks across subpopulations that split and merge.** Guide vectors track coordinate activation on the first front and in nearby masks. Later groups face an additional overlap objective. `interval` sets the number of generations between checks for shared or missing modes. Use binary or real variables whose bounds contain zero.

## Example

Run `python examples/algorithms/exam_mpmmea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MPMMEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each coordinate controls a sensor. Zero turns it off, one runs it at full power.
    # Six locations carry most of the signal. Weak sensors can be left inactive.
    signal = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5] + [0.02] * 24)

    def objectives(x):
        power = x.mean()
        loss = signal @ (1 - x) ** 2 / signal.sum()
        return power, loss

    problem = Problem(FloatVar([0.0] * 30, [1.0] * 30, name="power"), objectives=objectives)

    # A short interval demonstrates the checks for merging or splitting groups. Inspect solver.mask
    # and solver.groups after the run.
    model = MPMMEA(epoch=5, pop_size=24, seed=42, interval=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Both costs are fractions. Minimize the larger one to select a compromise.
    plan = min(front, key=lambda a: max(a.objectives))
    print("Active sensor indices", np.flatnonzero(plan.solution > 0))
    print("Power fraction and signal loss", plan.objectives)
```

## Reference and implementation review

[Y. Tian, R. Liu, X. Zhang, H. Ma, K. C. Tan, and Y. Jin, A multipopulation evolutionary algorithm for solving large-scale multimodal multiobjective optimization problems, IEEE Transactions on Evolutionary Computation, 2021, 25(3): 405-418](https://doi.org/10.1109/TEVC.2020.3044711).

The MATLAB version uses floor division to partition candidates, which can discard a remainder. MetaMoo distributes those slots across groups, limits division to groups of at least two and counts fresh evaluations after restructuring. Boolean activation frequencies are converted to real averages before smoothing. The default check interval is 50 generations.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/mpmmea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_mpmmea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_mpmmea.py) · [Catalogue](index.md)
