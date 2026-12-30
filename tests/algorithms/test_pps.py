import numpy as np

import metamoo as mm


def test_pull_schedule_and_infeasibility():
    trace = []

    class Trace(mm.PPS):
        def on_iteration_end(self, epoch):
            trace.append((self.stage, self.epsilon))

    p = mm.Problem(mm.FloatVar(0, 1), objectives=lambda x: (1.0, 1.0), constraints=lambda x: 2.0)
    m = Trace(5, 8, window=1, cutoff=0.8, seed=2)
    m.solve(p)
    assert [stage for stage, _ in trace] == ["push", "pull", "pull", "pull", "pull"]
    np.testing.assert_allclose([e for _, e in trace], [0, 1.8, 1.62, 0, 0])
    assert m.archive is None and all(not a.feasible for a in m.best_front)


def test_short_run_cannot_skip_pull():
    m = mm.PPS(2, 12, seed=0)
    m.solve(
        mm.Problem(mm.FloatVar(0, 1), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: 0.1 - x[0])
    )
    assert m.stage == "pull" and m.epsilon == 0
    assert m.archive and all(a.feasible for a in m.archive)
