# LMOCSO

**Accelerate losing particles using the change in velocity.** LMOCSO pairs particles using a random permutation. Larger nearest shifted distances win. Both the moved loser and a copy of the winner undergo polynomial mutation. The number of survivors depends on occupied directions. `ref_dirs` accepts a custom set of simplex directions.

## Example

```python
from metamoo import LMOCSO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=100)
    model = LMOCSO(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[Y. Tian, X. Zheng, X. Zhang, and Y. Jin, Efficient large-scale multi- objective optimization based on a competitive swarm optimizer, IEEE Transactions on Cybernetics, 2020, 50(8): 3696-3708](https://doi.org/10.1109/TCYB.2019.2906383).

The paper’s two-stage learning mechanism appears in the MATLAB update as an additional velocity-difference term with the same random coefficient. We retain that dependence, the winner velocities and one nondominated representative per occupied vector. The angle penalty uses epoch progress because the number of evaluations varies. The initial filter honors feasibility and the simplex design uses the requested size.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/lmocso.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_lmocso.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_lmocso.py) · [Catalogue](index.md)
