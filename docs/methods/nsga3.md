# NSGA-III

**Reference-line niching after non-dominated sorting.** Choose `n_divisions` for a simplex lattice or pass an explicit `ref_dirs` matrix. The solver fills underrepresented directions first. For an empty niche the closest candidate wins, while in populated niches selection is random. Inspect `model.ideal` for the running feasible ideal in minimization coordinates. Each update evaluates one population.

## Example

```python
from metamoo import NSGA3
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = NSGA3(epoch=5, pop_size=35, seed=42, n_divisions=3)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[K. Deb and H. Jain, An evolutionary many-objective optimization algorithm using reference-point based non-dominated sorting approach, part I: Solving problems with box constraints, IEEE Transactions on Evolutionary Computation, 2014, 18(4): 577-601](https://doi.org/10.1109/TEVC.2013.2281535).

Algorithms 2–4 of Part I describe intercept fitting, association and niching. The MATLAB code adds feasibility tournaments and tracks the best feasible coordinates seen so far. We use random mating on box problems, replacing the 0.2.0 rank tournament. When no feasible point exists the local ideal is used for scaling. MATLAB's NaN-only intercept check can miss infinite or non-positive intercepts. MetaMoo uses the observed spans in these cases and preserves the requested population size independently of the direction count.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nsga3.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nsga3.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nsga3.py) · [Catalogue](index.md)
