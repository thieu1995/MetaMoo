# MaOEA-IT

**Learn a decision subspace before optimizing reference lines independently.** `epoch` controls weighted convergence search. `line_steps` controls each subsequent axis and reference search. With population N and M objectives the second stage uses N × (M + N) × (1 + line_steps) evaluations. Choose a small population for exploratory runs.

## Example

Run `python examples/algorithms/exam_maoeait.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, MaOEAIT, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate a limited training effort across four skills. Each intensity is in [0, 1].
    # The scores below illustrate two teams with different skill priorities.
    weights = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.5]])

    def objectives(x):
        gaps = weights @ (1 - x) ** 2
        return x.mean(), gaps[0], gaps[1]

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="intensity"), objectives=objectives)

    # Use 12 directions and one step per line to limit the quadratic cost. Retain enough principal
    # components for 99% of the sample variance.
    model = MaOEAIT(epoch=5, pop_size=12, seed=42, line_steps=1, variance=0.99)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Inspect a plan whose average training effort is near half of the full program.
    plan = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    print("Intensity for each skill", plan.solution.round(2))
    print("Mean effort and the two team skill gaps", plan.objectives)
```

## Reference and implementation review

[Y. Sun, B. Xue, M. Zhang, G. G. Yen, A new two-stage evolutionary algorithm for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2019, 23(5): 748-761](https://doi.org/10.1109/TEVC.2018.2882166).

Sun et al. separate convergence and diversity. The supplied subspace routine keeps the first variables by index after counting singular values. This implementation projects trials onto the learned principal directions, centers each variable, clips to its bounds and recomputes the moving scalarization for both parents and children. The per-line budgets are explicit. Use real-valued decision variables.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/maoeait.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_maoeait.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_maoeait.py) · [Catalogue](index.md)
