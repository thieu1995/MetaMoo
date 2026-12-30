# NBLEA

**Nest a follower search inside a leader search.** This is a bilevel problem with a scalar objective at each level. Put the leader variables first and supply `upper_dims`. Return `(leader_loss, follower_loss)` in that order. Put leader constraints before follower constraints and set `upper_constraints` to their count. Each upper trial solves a new lower problem for `lower_steps` iterations. Inspect `leader` for the best upper solution.

## Example

Run `python examples/algorithms/exam_nblea.py` from an installed checkout. Edit the parameters in `build()` to try a different budget or seed.

```python
from metamoo import NBLEA, FloatVar, Problem


def build():
    # The leader picks u. For that fixed u the follower minimizes (v-u)^2 and prefers v=u.
    def objectives(x):
        u, v = x
        return (u - 0.7) ** 2 + (v - 0.3) ** 2, (v - u) ** 2

    task = Problem(FloatVar([0, 0], [1, 1]), objectives=objectives)
    # upper_dims=1 splits the decision vector after u. Increase lower_steps for a more accurate response.
    model = NBLEA(epoch=8, pop_size=12, upper_dims=1, lower_steps=8, seed=42)
    return task, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # The exact response gives a leader optimum at u=v=0.5. Check follower error separately.
    u, v = solver.leader.solution
    print("Leader decision and response", u, v)
    print("Response error", abs(v - u))
    print("Leader and follower evaluations", solver.upper_evaluations, solver.lower_evaluations)
```

## Reference and implementation review

[A. Sinha, P. Malo, K. Deb, Test problem construction for single-objective bilevel optimization, Evolutionary Computation, 2014, 22(3): 439-477](https://doi.org/10.1162/EVCO_a_00116).

Sinha, Malo and Deb describe a nested evolutionary baseline. The source uses a missing first objective to indicate follower evaluation. We select the relevant cost and constraint slice explicitly. A joint MetaMoo callback evaluates both values, and the two counters identify which level requested each evaluation. Three parent-centric offspring compete with two random incumbents per update. `best_front` contains the leader alone.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/metamoo/algorithms/nblea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/examples/algorithms/exam_nblea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/dev/0.3.0/tests/algorithms/test_nblea.py) · [Catalogue](index.md)
