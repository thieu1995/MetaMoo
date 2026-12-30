# DAEA

**Select binary feature subsets while limiting duplicate objective pairs.** Use a BinaryVar problem with two objectives. The first should measure subset size and the second prediction error. DAEA mates nearby trade-offs and retains different subsets of similar quality if their Hamming distance is large enough.

## Example

Run `python examples/algorithms/exam_daea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
import numpy as np

from metamoo import DAEA, BinaryVar, Problem


def build():
    """Use a fixed train and validation split for every candidate."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(90, 12))
    y = (x[:, 0] + x[:, 5] - x[:, 8] > 0).astype(float)
    bits = BinaryVar(n_vars=x.shape[1], name="features")

    def objectives(v):
        # Fit a linear score on the first 60 rows. Include an intercept for empty masks.
        mask = bits.decode(v).astype(bool)
        data = np.column_stack((np.ones(len(x)), x[:, mask]))
        coef = np.linalg.lstsq(data[:60], y[:60], rcond=None)[0]
        error = np.mean((data[60:] @ coef >= 0.5) != y[60:])
        return mask.sum(), error

    # DAEA uses the feature count in the first column when breaking density ties.
    return Problem(bits, objectives=objectives), DAEA(epoch=8, pop_size=24, seed=42)


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Pick the smallest subset among those with the lowest validation error.
    best = min(solver.best_front, key=lambda a: tuple(a.objectives[::-1]))
    print("Column indices", np.flatnonzero(best.solution))
    print("Feature count and validation error", best.objectives)
    print("Objective evaluations", solver.nfe_counter)
```

## Reference and implementation review

[H. Xu, B. Xue, and M. Zhang, A duplication analysis based evolutionary algorithm for bi-objective feature selection, IEEE Transactions on Evolutionary Computation, 2021, 25(2): 205-218](https://doi.org/10.1109/TEVC.2020.3016049).

The three mechanisms are neighborhood variation, duplicate analysis and balancing across feature counts. The supplied neighborhood can exceed the number of available parents, and its duplication threshold divides by subset size and D − 1. Python caps neighborhood size, handles empty masks, and restores the requested population size if the search space has fewer distinct bit strings.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/daea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_daea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_daea.py) · [Catalogue](index.md)
