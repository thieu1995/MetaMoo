# AdaW

**Generate weights from archive points in uncovered niches.** An external archive holds at most twice the population size. Each epoch visits all subproblems. Every five percent of the run, until the last tenth, isolated archive solutions can introduce a new direction. Redundant and then crowded directions are removed to restore the requested size.

## Example

```python
from metamoo import AdaW
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = AdaW(epoch=10, pop_size=24, seed=42, n_neighbors=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[M. Li and X. Yao, What weights work for you? Adapting weights for any Pareto front shape in decomposition-based evolutionary multiobjective optimisation, Evolutionary Computation, 2020, 28(2): 227-253](https://arxiv.org/abs/1709.02679).

Sections 3.2–3.6 agree with the two niche radii in the snapshot. Its admission test accepts any equality and its mode operation checks only one duplicate group. MetaMoo applies the objective-sum tie break in equation 4 and compares the worst weights across all groups tied for maximum multiplicity as specified after equation 7. A singleton archive has no measurable niche radius and skips adaptation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/adaw.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_adaw.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_adaw.py) · [Catalogue](index.md)
