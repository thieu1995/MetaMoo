"""Optimize a leader's price while a follower chooses a response using NBLEA.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_nblea.py
"""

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
