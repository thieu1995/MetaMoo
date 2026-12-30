# LMEA

**Cluster decision variables by their effect on objective vectors.** `samples` base designs and `probes` perturbations per coordinate estimate the direction and residual of each response. `checks` tests per pair detect interactions. `rounds` controls group optimization before diversity updates. All probes count toward the evaluation total.

## Example

Run `python examples/algorithms/exam_lmea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import LMEA, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Use small probe counts for the demo. Larger samples and more interaction checks improve the estimate at extra cost.
    solver = LMEA(epoch=3, pop_size=12, seed=42, samples=2, probes=6, checks=2, rounds=2)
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

[X. Zhang, Y. Tian, R. Cheng, and Y. Jin, A decision variable clustering based evolutionary algorithm for large-scale many-objective optimization, IEEE Transactions on Evolutionary Computation, 2018, 22(1): 97-112](https://doi.org/10.1109/TEVC.2016.2600642).

The clustering, sign-change detection, alternating convergence and distribution steps follow Zhang et al. We use seeded clustering, bounded polynomial mutation and explicit handling of constant objective columns. Distribution updates are skipped for empty position sets. When all variables are positional, only distribution search runs.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/lmea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_lmea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_lmea.py) · [Catalogue](index.md)
