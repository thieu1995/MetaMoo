# AB-SAEA

**Switch from angle-only selection to angle-penalized surrogate infill.** The adaptive acquisition score blends scaled predictive means and variances. `initial` controls the Latin design. `inner` counts predicted generations and `mu` caps the number of true observations per epoch. Use continuous, box-bounded problems.

## Example

Run `python examples/algorithms/exam_absaea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import ABSAEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate a limited training effort across four skills. Each intensity is in [0, 1].
    # The scores below illustrate two teams with different skill priorities.
    weights = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.5]])

    def objectives(x):
        gaps = weights @ (1 - x) ** 2
        return x.mean(), gaps[0], gaps[1]

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="intensity"), objectives=objectives)

    # The predictor ranks the trials. At most three distinct designs reach the real objectives per
    # epoch.
    model = ABSAEA(epoch=4, pop_size=16, seed=42, mu=3, inner=6, initial=20)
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
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[X. Wang, Y. Jin, S. Schmitt and M. Olhofer, An adaptive Bayesian approach to surrogate-assisted evolutionary multi-objective optimization, Information Sciences 519 (2020), 317–331](https://doi.org/10.1016/j.ins.2020.01.048).

The paper describes an adaptive acquisition function and an angle-to-APD switch. We use the snapshot’s cosine schedule and additive variance term, with range scaling for signed objectives. Its training subsampling draws both parts from the elite prefix. We sample the second part without replacement from the remaining observations. We also honor mu in place of the hard-coded five and exclude previously evaluated designs.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/absaea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_absaea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_absaea.py) · [Catalogue](index.md)
