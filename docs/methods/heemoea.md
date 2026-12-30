# HeE-MOEA

**Heterogeneous ensemble lower confidence bounds.** Nine regressors combine three feature views with three model families. A genetic search minimizes the mean prediction minus twice the sample deviation per objective. Real evaluations use the centers of decision clusters.

## Example

Run `python examples/algorithms/exam_heemoea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FloatVar, HeEMOEA, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Increase batch for parallel experiments. Only the cluster centers call the real objectives.
    solver = HeEMOEA(epoch=4, pop_size=16, seed=42, batch=3, inner=4)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Look for a compromise near the diagonal. The exact equal-loss point is (0.5, 0.5).
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[D. Guo, Y. Jin, J. Ding, and T. Chai. Heterogeneous ensemble-based infill criterion for evolutionary multiobjective optimization of expensive problems. IEEE Transactions on Cybernetics, 2019, 49(3): 1012-1025](https://doi.org/10.1109/TCYB.2018.2794503).

The PCA threshold of 95%, swarm-selected features and untransformed view follow the supplied ensemble. We implement Gaussian RBF interpolation, clustered radial features and squared epsilon-insensitive kernel regression locally. This changes the MATLAB toolbox and LIBSVM defaults. The feature swarm uses centered pairwise distances, avoiding the scalar matrix norms in the supplied dependence code.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/heemoea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_heemoea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_heemoea.py) · [Catalogue](index.md)
