# SMOA

**Infer missing designs from a sampled front.** Provide `designs` as an array of encoded decisions or omit it to start from a Latin design. Each epoch estimates front radii and decision vectors over `directions` simplex samples and evaluates a maximin batch of `pop_size` new designs. Use one epoch for a single supervised pass.

## Example

Run `python examples/algorithms/exam_smoa.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import SMOA, FloatVar, Problem


def build():
    # Each row is one previously discovered design. Replace this with your own decision matrix.
    designs = np.array([[0.0], [0.25], [0.75], [1.0]])
    problem = Problem(FloatVar([0], [1]), objectives=lambda x: (x[0] ** 2, (1 - x[0]) ** 2))
    # A single model fit supplies six new points chosen from 51 candidate directions.
    solver = SMOA(epoch=1, pop_size=6, designs=designs, directions=51, seed=42)
    return problem, solver


if __name__ == "__main__":
    task, model = build()
    model.solve(task)
    # Training designs are evaluated as well. Check how the solver filled the central gap.
    print("Evaluations including training data", model.nfe_counter)
    print("Sorted designs", np.sort(model.pop.get_solutions().ravel()))
```

## Reference and implementation review

[T. Takagi, K. Takadama, and H. Sato, Supervised multi-objective optimization algorithm using estimation, Proceedings of the IEEE Congress on Evolutionary Computation, 2022](https://doi.org/10.1109/CEC55065.2022.9870375).

Takagi et al. estimate outcomes and decisions from direction. The input routine in the supplied code opens a desktop dialog and its fallback uses an undefined M. We take arrays, use a Gaussian radial basis model with an affine tail, and choose a fixed batch on an exact-size simplex lattice. Negative costs are translated before extracting directions. Training evaluations count towards the total.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/smoa.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_smoa.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_smoa.py) · [Catalogue](index.md)
