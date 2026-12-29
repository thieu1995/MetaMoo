import numpy as np

import metamoo as mm


def test_plus_recomputes_dominated_neighborhoods():
    values = np.array([[0, 0], [1, 5], [2, 4], [3, 3], [5, 1], [6, 6]])
    scores, distances = mm.SPEA2Plus.fitness(values)
    assert set(mm.SPEA2Plus.survivors(scores, distances, 3)) == {0, 1, 4}


def test_balanced_tie():
    front = [mm.Agent(objectives=[x, 1 - x]) for x in [0] * 6 + [1] * 6]
    selector = mm.BalancedNSGA2(1, 6, seed=4).selector
    survivors = selector.truncate(front, 8)
    assert len(set(survivors)) == 8
    assert sum(i < 6 for i in survivors) == 4


def test_truthful_duplicates_and_constant_axis():
    from metamoo.algorithms.truthful_nsga2 import truthful_crowding

    values = [[0, 1, 5], [0.5, 0.5, 5], [0.5, 0.5, 5], [1, 0, 5]]
    np.testing.assert_array_equal(truthful_crowding(values), [np.inf, 3, 0, np.inf])


def test_differential_trial_forces_one_donor_coordinate():
    m = mm.NSDE(1, 4, cr=0, scale=0.5, seed=0)
    values = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [7.0, 7.0]])
    assert np.count_nonzero(m.trial(values, 0)) == 1
    with np.testing.assert_raises(ValueError):
        mm.NSDE(1, 4, cr=2)


def test_gde3_competition():
    a, b, c = [mm.Agent(objectives=v) for v in [[1, 2], [0, 1], [2, 0]]]
    solver = mm.GDE3(1, 4)
    assert solver.compete(a, b) == [b]
    assert solver.compete(b, a) == [b]
    assert solver.compete(b, c) == [b, c]


def test_nsder_reference_directions():
    from metamoo.core.benchmark import get_simple_problem

    model = mm.NSDER(1, 10, n_divisions=3, seed=0)
    model.solve(get_simple_problem())
    assert model.ref_points.shape == (10, 3)
    np.testing.assert_allclose(model.ref_points.sum(axis=1), 1)


def test_age_geometry():
    from metamoo.algorithms.age2 import curvature, geodesics

    np.testing.assert_allclose(curvature(np.array([2**-0.5] * 2)), 2, atol=1e-6)
    np.testing.assert_allclose(curvature(np.array([0.5, 0.5])), 1)
    distances = geodesics(np.eye(2), 2.0)
    np.testing.assert_allclose(distances[0, 1], 2 * np.sqrt(2 - np.sqrt(2)))
    np.testing.assert_allclose(distances, distances.T)
    m = mm.AGEMOEA2(2, 6, seed=0)
    m.solve(mm.Problem(mm.FloatVar(), objectives=lambda x: (0, 0, 0)))
    assert len(m.best_front) == 6


def test_current_recalculates_after_deletion():
    front = [mm.Agent(objectives=[x, 1 - x]) for x in [0, 0.2, 0.21, 0.22, 0.7, 1]]
    selected = mm.CurrentNSGA2(1, 4).selector.truncate(front, 4)
    assert selected == [0, 3, 4, 5]


def test_dynamic_phase_boundaries():
    class Trace(mm.DynamicNSGA2):
        def on_iteration_end(self, epoch):
            trace.append((self.nfe_counter, len(self.pop.agents)))

    model = Trace(5, 20, tau=8, seed=42)
    problem = mm.Problem(mm.FloatVar(), objectives=lambda x: (x[0], x[0]), directions=("min", "max"))
    for _ in range(2):
        trace = []
        model.solve(problem)
        assert trace == [(8, 4), (12, 8), (20, 16), (36, 20), (56, 20)]
        assert len(model.best_front) == 20
