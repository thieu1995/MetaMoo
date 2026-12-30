# RMOEA-DVA

**Separate coordinates by sensitivity to perturbation ranks.** At `anchors` designs per coordinate, estimate rank variation from `probes` uniform perturbations of relative width `radius`. `theta` separates low- and high-sensitivity variables. High-sensitivity offspring compete with an additional dominance robustness penalty.

## Example

Run `python examples/algorithms/exam_rmoeadva.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import RMOEADVA, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Use 5% of each decision range as the perturbation radius. The reported objectives are nominal.
    solver = RMOEADVA(epoch=3, pop_size=12, seed=42, anchors=4, probes=6, radius=0.05, theta=0.3)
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

[J. Liu, Y. Liu, Y. Jin, and F. Li, A decision variable assortment-based evolutionary algorithm for dominance robust multiobjective optimization, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2022, 52(5): 3360-3375](https://doi.org/10.1109/TSMC.2021.3067785).

Liu et al. use the distribution of dominance ranks within local perturbation sets. We expose the perturbation count and radius on the optimizer, count each evaluation, map constant rank spreads to zero, and favor smaller robustness penalties in both survival and mating. The supplied mating call negates the penalty as if it were crowding.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/rmoeadva.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_rmoeadva.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_rmoeadva.py) · [Catalogue](index.md)
