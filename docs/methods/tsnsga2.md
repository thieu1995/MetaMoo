# TS-NSGA-II

**Switch from subregion competition to level-based directional sampling.** With M objectives the second stage begins at the fraction 1 − 0.6/M of the evaluation budget. It shortlists Pareto layers by distance from the ideal in normalized coordinates, then assigns a distinct survivor per direction. Mating favors less populated directions after the switch.

## Example

```python
from metamoo import TSNSGA2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = TSNSGA2(epoch=8, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[F. Ming, W. Gong, and L. Wang, A two-stage evolutionary algorithm with balanced convergence and diversity for many-objective optimization, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2022, 52(10): 6222-6234](https://doi.org/10.1109/TSMC.2022.3143657).

The article specifies a convergence phase followed by level-based diversity selection. MATLAB implements the first stage with the same PBI comparison used in RPD-NSGA-II. Its second stage checks the row count of a row vector, so it can accidentally admit every level. We count candidates, keep ties at the cutoff and rescale after each direction as in the snapshot. The level intervals start at the ideal.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/tsnsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_tsnsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_tsnsga2.py) · [Catalogue](index.md)
