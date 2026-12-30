# MOEA-D-DE

**Differential trials with local or global bounded replacement.** For each target, select two distinct donor indices uniformly in its neighborhood with probability `delta=0.9`, otherwise in the population. Add a scaled difference (`scale=0.5`) on coordinates selected with `cr=1`. Polynomial mutation uses `eta=20` and probability 1/d by default. An accepted trial replaces at most `max_replacements=2` incumbents. One sweep costs N evaluations.

## Example

Run `python examples/algorithms/exam_moead_de.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import MOEADDE
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Allow at most two replacements per trial. Delta sets the probability of local mating.
    model = MOEADDE(epoch=5, pop_size=24, seed=42, n_neighbors=5, delta=0.9, max_replacements=2)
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

[H. Li and Q. Zhang, Multiobjective optimization problems with complicated Pareto sets, MOEA/D and NSGA-II, IEEE Transactions on Evolutionary Computation, 2009, 13(2): 284-302](https://repository.essex.ac.uk/1973/).

Li and Zhang's Steps 2.1–2.5 use the target as the DE base, add mutation, then randomly reset invalid coordinates. The MATLAB operator clips before bounded mutation. The Python default follows the paper's mutation and random reset. A supplied repairer overrides the reset, and a supplied mutator overrides polynomial perturbation. As in the snapshot the donor set can contain the target.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/moead_de.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_moead_de.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_moead_de.py) · [Catalogue](index.md)
