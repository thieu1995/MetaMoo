# SparseEA

**Learn which variables to activate using one-coordinate probes.** Real intervals must contain zero. Binary variables are also supported. Each solution has a latent value vector and a binary mask. Initialization evaluates `pop_size` designs plus five probes per dimension for real or mixed data and one for binary data by default. `probes` overrides the number of rounds.

## Example

```python
from metamoo import SparseEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=40)
    model = SparseEA(epoch=5, pop_size=24, seed=42, probes=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[Y. Tian, X. Zhang, C. Wang, and Y. Jin, An evolutionary algorithm for large-scale sparse multi-objective optimization problems, IEEE Transactions on Evolutionary Computation, 2020, 24(2): 380-393](https://doi.org/10.1109/TEVC.2019.2918140).

The original method couples variable fitness and sparse masks. The MATLAB code retains dense latent rows for all probes. We evaluate probes in blocks and sample unused coordinates only for survivors. Feature ranks use constraint-aware sorting. As in the snapshot, better variables tend to enter the mask and worse ones tend to leave. If there are too few unique objective rows, we retain some repeats to fill the population.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/sparseea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_sparseea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_sparseea.py) · [Catalogue](index.md)
