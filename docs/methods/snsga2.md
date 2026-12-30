# S-NSGA-II

**Sample sparse stripes and vary values separately from zero patterns.** Use continuous decision variables whose intervals include zero. `sparsity` gives the endpoints of the initial zero fraction. S-SBX exchanges mismatched support entries between siblings. S-PM perturbs nonzero values and occasionally changes the target zero fraction.

## Example

```python
from metamoo import SNSGA2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=100)
    model = SNSGA2(epoch=5, pop_size=24, seed=42, sparsity=(0.7, 0.95))
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[I. Kropp, A. Pouyan Nejadhashemi, and K. Deb, Improved evolutionary operators for sparse large-scale multiobjective optimization problems, IEEE Transactions on Evolutionary Computation, 2023](https://doi.org/10.1109/TEVC.2023.3256183).

The authors identify VSSPS, S-SBX and S-PM. We use contiguous stripes of varying widths, wrapping at the dimension boundary without the snapshot’s gap filling. The MATLAB swap routine indexes scalar bounds by variable positions. We exchange a random fraction of mismatches directly. Sampling is masked before evaluation and a final odd child is handled without changing the budget.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/snsga2.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_snsga2.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_snsga2.py) · [Catalogue](index.md)
