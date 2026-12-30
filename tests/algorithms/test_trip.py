from metamoo import FloatVar, Problem, TriP


def test_three_population_budget():
    m = TriP(3, 10, seed=7)
    m.solve(
        Problem(
            FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: (x[0] - 0.8,)
        )
    )
    assert m.nfe_counter == 90 and len(m.relaxed) == len(m.strict) == 10
    assert m.stage == "pull" and all(a.feasible for a in m.best_front)
