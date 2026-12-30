# TriMOEA-TA&R

**Recombine locally converged decisions with a diverse trade-off archive.** `probes` and `checks` determine the cost of variable and interaction analysis. `share` controls parent allocation to convergence niches, and `radius` is a Chebyshev distance in normalized decision space. Final recombination may return more than `pop_size` designs.

## Example

Run `python examples/algorithms/exam_trimoeatar.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import FloatVar, Problem, TriMOEATAR


def build():
    # The second coordinate can lie near -1 or +1 with the same objective values.
    def objectives(x):
        penalty = (x[1] ** 2 - 1) ** 2
        return x[0] + penalty, 1 - x[0] + penalty

    task = Problem(FloatVar([0, -2], [1, 2]), objectives=objectives)
    # Change radius to tune the minimum separation between decision niches.
    model = TriMOEATAR(epoch=10, pop_size=24, probes=8, checks=2, radius=0.12, seed=42)
    return task, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Count both signs separately, even if the two fronts overlap in objective space.
    x = [a.solution[1] for a in solver.best_front]
    print("Negative and nonnegative locations", sum(t < 0 for t in x), sum(t >= 0 for t in x))
    print("Evaluations including probes", solver.nfe_counter)
```

## Reference and implementation review

[Y. Liu, G. G. Yen, and D. Gong, A multi-modal multi-objective evolutionary algorithm using two-archive and recombination strategies, IEEE Transactions on Evolutionary Computation, 2019, 23(4): 660-674](https://doi.org/10.1109/TEVC.2018.2879406).

Liu et al. separate independent convergence variables from the rest. We propagate interactions by graph components, apply niche ranks to the convergence archive and distribute remaining variables by objective direction. The source directly calls its objective routine during screening. Here all screening and terminal recombination evaluations are counted.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/trimoeatar.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_trimoeatar.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_trimoeatar.py) · [Catalogue](index.md)
