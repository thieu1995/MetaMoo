# A-NSGA-III

**Adaptive simplex directions for crowded NSGA-III niches.** After survival, a direction with at least two associated solutions receives a centered simplex of trial directions. Directions outside the first orthant and duplicates are discarded. Original directions persist. Only occupied additions survive. Pass `n_divisions` for a regular lattice or `ref_dirs` and an optional positive `interval` for a custom set. The default step is the smallest pairwise Euclidean distance divided by √2. Adaptation uses no extra evaluations. Inspect `model.ref_points` after solving.

## Example

```python
from metamoo import ANSGA3
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3)
    model = ANSGA3(epoch=5, pop_size=24, seed=42, n_divisions=3)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[H. Jain and K. Deb, An evolutionary many-objective optimization algorithm using reference-point based non-dominated sorting approach, part II: Handling constraints and extending to an adaptive approach, IEEE Transactions on Evolutionary Computation, 2014, 18(4): 602-622](https://doi.org/10.1109/TEVC.2013.2281534).

The MATLAB routine matches the crowded-niche trigger and centered offset in [Jain and Deb's description, Algorithm 2](https://www.egr.msu.edu/~kdeb/papers/c2013014.pdf). It reassociates unnormalized objectives and assumes the initial direction count is the population size. MetaMoo uses the normalized NSGA-III coordinates for both stages, keeps the actual supplied directions, and expands each crowded center once per adaptation. This avoids sensitivity to objective units and repeated work when the population contains copies.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ansga3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ansga3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ansga3.py) · [Catalogue](index.md)
