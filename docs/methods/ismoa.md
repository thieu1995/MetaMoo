# I-SMOA

**Iteratively refine a supervised front one sample at a time.** Each epoch adds a single design and refits the model on the next pass. `pop_size` controls the initial Latin sample when no `designs` matrix is provided. Access all observed decisions via `model.pop.get_solutions()`.

## Example

Run `python examples/algorithms/exam_ismoa.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import ISMOA, FloatVar, Problem


def build():
    # Each row is one previously discovered design. Replace this with your own decision matrix.
    designs = np.array([[0.0], [0.25], [0.75], [1.0]])
    problem = Problem(FloatVar([0], [1]), objectives=lambda x: (x[0] ** 2, (1 - x[0]) ** 2))
    # Five epochs add five designs. Each prediction uses all earlier observations.
    solver = ISMOA(epoch=5, pop_size=6, designs=designs, directions=51, seed=42)
    return problem, solver


if __name__ == "__main__":
    task, model = build()
    model.solve(task)
    # Training designs are evaluated as well. Check how the solver filled the central gap.
    print("Evaluations including training data", model.nfe_counter)
    print("Sorted designs", np.sort(model.pop.get_solutions().ravel()))
```

## Reference and implementation review

[T. Takagi, K. Takadama, and H. Sato, Pareto front upconvert by iterative estimation modeling and solution sampling, Proceedings of The 12th Edition of International Conference Series on Evolutionary Multi- Criterion Optimization, Lecture Notes in Computer Science, 2023, 13970: 218–230](https://doi.org/10.1007/978-3-031-27250-9_16).

The iterative update in Takagi et al. resamples the largest predicted gap after every true evaluation. The MATLAB loop tests the size of a population object against a global budget. Here an explicit epoch counts one new evaluation. Data input, signed costs, exact-size direction set and radial model use the [SMOA](smoa.md) conventions.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/ismoa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_ismoa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_ismoa.py) · [Catalogue](index.md)
