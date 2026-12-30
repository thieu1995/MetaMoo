# SSCEA

**Vary convergence and diversity subspaces using two archives.** `samples` and `probes` control the initial variable analysis. The convergence archive grows quadratically. In early generations only convergence coordinates change. Later either subspace can supply the next batch. Each epoch evaluates one crossover and one mutation batch.

## Example

Run `python examples/algorithms/exam_sscea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import SSCEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # The initial analysis costs samples × probes evaluations per coordinate. Compare model.distance
    # and model.positions to inspect the partition.
    model = SSCEA(epoch=5, pop_size=16, seed=42, samples=2, probes=6)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # DTLZ2 has a unit-sphere front. A smaller radial gap means closer convergence.
    radii = np.linalg.norm([a.objectives for a in front], axis=1)
    print("Mean radial gap", np.mean(np.abs(radii - 1)))
    print("One objective vector", front[0].objectives)
```

## Reference and implementation review

[G. Liu, Z. Pei, N. Liu, and Y. Tian, Subspace segmentation based co-evolutionary algorithm for balancing convergence and diversity in many-objective optimization, Swarm and Evolutionary Computation, 2023](https://doi.org/10.1016/j.swevo.2023.101410).

The supplied SSCEA code calls VariableClustering without a local definition. The matching routine in LMEA supplies the response analysis, now shared by both implementations. We retain the growing indicator archive and angular diversity selection described by Liu et al., map extreme indices back to the complete front and fall back to the other subspace when one is empty.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/sscea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_sscea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_sscea.py) · [Catalogue](index.md)
