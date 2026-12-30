# VaEA

**Fill angular gaps and replace near-collinear points by better converged neighbors.** When the first Pareto front overflows, seed selection with axis extremes and low normalized sums. Each further step maximizes minimum angle to the selected set. A candidate close enough to an incumbent can replace it if its normalized sum is smaller.

## Example

```python
from metamoo import VaEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = VaEA(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[Y. Xiang, Y. Zhou, M. Li, and Z. Chen, A vector angle-based evolutionary algorithm for unconstrained many-objective optimization, IEEE Transactions on Evolutionary Computation, 2017, 21(1): 131-152](https://doi.org/10.1109/TEVC.2016.2587808).

The authors’ method combines vector-angle association and replacement. We use the threshold and neighborhood check in the MATLAB source. Its initial union of extremes and low-sum points can exceed N on small populations. Python caps the seed set, uses normalized coordinates consistently and locks already accepted earlier fronts.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/vaea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_vaea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_vaea.py) · [Catalogue](index.md)
