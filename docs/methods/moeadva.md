# MOEA-DVA

**Separate diversity variables from interacting convergence groups.** `probes` sets the size of each stratified coordinate sweep. `checks` controls the cost of pairwise sign-reversal tests. Differential evolution updates one convergence group at a time, with neighbours defined in diversity coordinates.

## Example

Run `python examples/algorithms/exam_moeadva.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADVA, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Changing x[0] trades one loss against the other. Reducing abs(x[1]) helps both.
    problem = Problem(
        FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x[0] + x[1] ** 2, 1 - x[0] + x[1] ** 2)
    )
    # Minimize travel and effort. The first variable creates a trade-off and the second can improve both losses.
    solver = MOEADVA(epoch=4, pop_size=12, seed=42, probes=6, checks=2)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # The equal-loss optimum is (0.5, 0). Check both coordinates.
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[X. Ma, F. Liu, Y. Qi, X. Wang, L. Li, L. Jiao, M. Yin, and M. Gong, A multiobjective evolutionary algorithm based on decision variable analyses for multiobjective optimization problems with large-scale variables, IEEE Transactions Evolutionary Computation, 2016, 20(2): 275-298](https://doi.org/10.1109/TEVC.2015.2455812).

Ma et al. distinguish variables by dominance structure. We initialize one diversity coordinate on a uniform grid and use a seeded Latin design for two to four, replacing the supplied uniform-design lookup. Interaction probes count as evaluations. If every variable produces a trade-off, a full-vector Pareto step avoids the source's empty group loop.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moeadva.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moeadva.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moeadva.py) · [Catalogue](index.md)
