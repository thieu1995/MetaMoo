# S3-CMA-ES

**Optimize interaction groups with small covariance-adapting subpopulations.** `probes` determines one-variable screening cost. Pairwise interaction checks on the remaining coordinates are quadratic. `group_size` caps blocks of separable variables, while interacting components stay together. `position_steps` sets the number of differential sweeps when restarting.

## Example

Run `python examples/algorithms/exam_s3cmaes.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import S3CMAES, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Shorten classification and position search here. nfe_counter includes both and every subpopulation sample.
    solver = S3CMAES(epoch=4, pop_size=10, seed=42, probes=6, position_steps=3, batch=6)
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

[H. Chen, R. Cheng, J. Wen, H. Li, and J. Weng, Solving large-scale many-objective optimization problems by covariance matrix adaptation evolution strategy with scalable small subpopulations, Information Sciences, 2020, 509: 457-469](https://doi.org/10.1016/j.ins.2018.10.007).

Chen et al. combine control-variable analysis, interaction grouping and small CMA searches. The supplied grouping concatenates position variables first, and the sampling operator clips every dimension to [0, 10]. We retain the original coordinate indices and apply the problem bounds. Each subpopulation keeps its best evaluated context across group updates. The restart trigger uses epochs and the archive uses fractional distance.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/s3cmaes.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_s3cmaes.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_s3cmaes.py) · [Catalogue](index.md)
