# ESBCEO

**Entropy-guided Bayesian coevolution.** Local Gaussian processes guide parallel decomposition and reference-vector searches. Every third round mixes their fronts. A cosine schedule trades convergence for local decision entropy when selecting up to `batch` evaluations.

## Example

Run `python examples/algorithms/exam_esbceo.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import ESBCEO, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Set batch to the number of real trials affordable per epoch. local controls the training neighborhood.
    solver = ESBCEO(epoch=4, pop_size=16, seed=42, inner=4, batch=3, local=12)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Look for a compromise near the diagonal. The exact equal-loss point is (0.5, 0.5).
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[H. Bian, J. Tian, J. Yu, and H. Yu, Bayesian co-evolutionary optimization based entropy search for high-dimensional many-objective optimization, Knowledge-Based Systems, 2023, 274: 110630](https://doi.org/10.1016/j.knosys.2023.110630).

The supplied model sorts negated distances, its vector selector indexes only the parent objectives, and the entropy routine assumes ten variables. Here local fits use nearest sites, both generations participate, and entropy uses every range-scaled coordinate. The distance-minus-entropy acquisition is minimized so smaller distances and higher entropy are rewarded. A finite kernel grid replaces DACE.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/esbceo.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_esbceo.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_esbceo.py) · [Catalogue](index.md)
