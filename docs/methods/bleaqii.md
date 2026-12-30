# BLEAQ-II

**Approximate both the optimal response and the lower optimal value.** Use the same two-level interface as [NBLEA](nblea.md). `tolerance` limits held-out error. The response model predicts follower coordinates directly. The value model constrains a local upper-level optimization. If the local fit is unreliable, the algorithm performs a nested search. Inspect `mapping_counts` for the decisions made during a run.

## Example

Run `python examples/algorithms/exam_bleaqii.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import BLEAQII, FloatVar, Problem


def build():
    # The leader picks u. For that fixed u the follower minimizes (v-u)^2 and prefers v=u.
    def objectives(x):
        u, v = x
        return (u - 0.7) ** 2 + (v - 0.3) ** 2, (v - u) ** 2

    task = Problem(FloatVar([0, 0], [1, 1]), objectives=objectives)
    # upper_dims=1 splits the decision vector after u. A local model can replace some follower searches.
    model = BLEAQII(epoch=8, pop_size=12, upper_dims=1, lower_steps=8, seed=42)
    return task, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # The exact response gives a leader optimum at u=v=0.5. Check follower error separately.
    u, v = solver.leader.solution
    print("Leader decision and response", u, v)
    print("Response, value and nested counts", solver.mapping_counts)
    print("Response error", abs(v - u))
    print("Leader and follower evaluations", solver.upper_evaluations, solver.lower_evaluations)
```

## Reference and implementation review

[A. Sinha, Z. Lu, K. Deb and P. Malo, Bilevel optimization based on iterative approximation of multiple mappings, Journal of Heuristics, 2020, 26, 151–185](https://doi.org/10.1007/s10732-019-09426-9).

Sinha et al. describe simultaneous reaction-set and optimal-value approximations. The supplied mapping code uses the length of a structure for distances, which can leave most distances zero. We sort all trusted points, use held-out errors and solve bounded quadratic subproblems with SciPy SLSQP. Untrusted and out-of-box candidates fall back to a warm-started solve. The compact implementation uses a local quadratic step on population collapse and fully evaluated joint callbacks. Approximate follower responses carry no optimality guarantee.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/bleaqii.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_bleaqii.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_bleaqii.py) · [Catalogue](index.md)
