# ParEGO

**Search for expected improvement under random augmented Chebyshev weights.** After `initial` Latin hypercube evaluations (default 11D−1), each epoch adds one expensive point. `pop_size` controls both the direction count and acquisition search width, `inner` controls the number of genetic updates. `rho` augments the scalarization by a weighted sum. The working population contains all true observations.

## Example

```python
from metamoo import ParEGO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=2)
    model = ParEGO(epoch=4, pop_size=24, seed=42, initial=16, inner=8)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
```

## Reference and implementation review

[J. Knowles, ParEGO: A hybrid algorithm with on-line landscape approximation for expensive multiobjective optimization problems, IEEE Transactions on Evolutionary Computation, 2006, 10(1): 50-66](https://doi.org/10.1109/TEVC.2005.851274).

The original paper and the [authors’ budget study](https://whitehorseradar.co.uk/PublicationsUPDAT/conf_2005_EMO_budget.pdf#page=7) describe maximizing expected improvement and mixing elite with random observations above the training cap. The MATLAB code keeps only elite points and also deletes equal scalar responses at different locations. We sample half at random and merge only coincident inputs. The surrogate uses the shared isotropic Gaussian model. Zero predictive variance gives deterministic improvement.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/parego.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_parego.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_parego.py) · [Catalogue](index.md)
