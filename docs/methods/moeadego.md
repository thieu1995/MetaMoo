# MOEA-D-EGO

**Optimize expected improvement for many subproblems with local Gaussian processes.** `initial` defaults to 11D − 1. `pop_size` sets the number of decomposition weights. Fit each local predictor on at most `local` observations and add a cluster for each `stride` additional points. Each epoch evaluates at most `batch` new sites after `inner` surrogate sweeps.

## Example

Run `python examples/algorithms/exam_moeadego.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import MOEADEGO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate a limited training effort across four skills. Each intensity is in [0, 1].
    # The scores below illustrate two teams with different skill priorities.
    weights = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.5]])

    def objectives(x):
        gaps = weights @ (1 - x) ** 2
        return x.mean(), gaps[0], gaps[1]

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="intensity"), objectives=objectives)

    # Use four cheap DE sweeps to propose three distinct sites for true evaluation per epoch.
    model = MOEADEGO(epoch=3, pop_size=18, seed=42, initial=20, batch=3, inner=4, local=16)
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

[Q. Zhang, W. Liu, E. Tsang, and B. Virginas, Expensive multiobjective optimization by MOEA/D with Gaussian process model, IEEE Transactions on Evolutionary Computation, 2010, 14(3): 456-474](https://doi.org/10.1109/TEVC.2009.2033671).

The paper maximizes expected improvement per subproblem using fuzzy cluster models. The MATLAB helper sorts negative distances and takes the farthest training samples. It also optimizes predicted scalar values before using a shared improvement threshold. We fit on nearest observations, use a separate incumbent per weight and optimize improvement directly. The Gaussian maximum approximation includes the joint deviation factor in the second moment. We cluster distinct trials for batch selection and use a common fixed observed ideal per epoch.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/moeadego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_moeadego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_moeadego.py) · [Catalogue](index.md)
