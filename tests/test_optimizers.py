import numpy as np
import pytest

import metamoo as mm


def printing_problem():
    return mm.Problem(
        mm.FloatVar([0, 0], [1, 1], name="speeds"),
        objectives=lambda x: (1.5 * x[0] ** 2 + 0.6 * x[1] ** 2, 60 * x[0] + 40 * x[1]),
        directions=("min", "max"),
    )


def location_problem():
    districts = np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 3.0]])
    return mm.Problem(
        mm.FloatVar([0, 0], [4, 3], name="location"),
        objectives=lambda x: np.linalg.norm(districts - x, axis=1),
    )


def interactive(**kwargs):
    return mm.IMOPSO(leader_selector=lambda agents: agents[:2], **kwargs)


ALGORITHMS = [
    mm.CurrentNSGA2,
    mm.AGEMOEA2,
    mm.NSDER,
    mm.GDE3,
    mm.NSDE,
    mm.TruthfulNSGA2,
    mm.BalancedNSGA2,
    mm.SPEA2Plus,
    mm.MOEAD,
    mm.SPEA2,
    mm.NSGA1,
    mm.NSGA2,
    mm.NSGA3,
    mm.MOPSO,
    mm.MOGWO,
    interactive,
]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("factory", [printing_problem, location_problem])
def test_solver_returns_repeatable_nondominated_solutions(algorithm, factory):
    problem = factory()
    model = algorithm(epoch=4, pop_size=12, seed=0, save_history=True)
    fronts = model.solve(problem)
    assert sum(map(len, fronts)) == 12
    assert model.nfe_counter == 60
    assert model.nfe_per_epoch == 12
    assert len(model.history) == 4
    assert 0 < len(model.best_front) <= 12
    for a in model.best_front:
        assert not any(model.dominates(b, a) for b in model.best_front)
        np.testing.assert_allclose(a.objectives, problem.objectives(a.solution))
        assert np.all(a.solution >= problem.lb) and np.all(a.solution <= problem.ub)
    solutions = model.pop.get_solutions()
    history = model.history
    model.solve(problem)
    np.testing.assert_array_equal(solutions, model.pop.get_solutions())
    for a, b in zip(history, model.history):
        np.testing.assert_array_equal(a, b)
    model.solve(factory(), seed=1)
    assert not np.array_equal(solutions, model.pop.get_solutions())


def test_operators_and_problem_seed():
    p = mm.Problem(
        [mm.FloatVar(name="x"), mm.FloatVar(name="y")],
        seed=14,
        objectives=lambda x: np.array([x.sum(), -x.sum()]),
    )
    assert p.n_objs == 2
    x = p.generate_solution()
    assert x[0] != x[1]
    p.set_seed(14)
    np.testing.assert_array_equal(x, p.generate_solution())
    model = mm.NSGA2(
        4,
        10,
        mm.MultiPointsCrossover(),
        mm.GaussianFlipMutator(scale=100, mutation_rate=1),
        repairer=mm.UniformRandomRepair(p.lb, p.ub),
    )
    model.solve(p)
    first = model.pop.get_solutions()
    model.solve(p)
    np.testing.assert_array_equal(first, model.pop.get_solutions())


def test_small_archive():
    p = mm.Problem(mm.FloatVar(), objectives=lambda x: [1, 1])
    m = mm.MOGWO(3, 2)
    m.solve(p)
    assert len(m.archive) == 1


def test_spea2_strength_and_truncation():
    scores, _ = mm.SPEA2.fitness(np.array([[0, 0], [1, 1], [2, 2]]))
    np.testing.assert_array_equal(np.floor(scores), [0, 2, 3])
    scores, distances = mm.SPEA2.fitness(np.array([[0, 3], [1, 2], [1, 2], [3, 0]]))
    keep = mm.SPEA2.survivors(scores, distances, 3)
    assert 0 in keep and 3 in keep and len(set(keep) & {1, 2}) == 1


def test_moead_service_weights_and_neighbors():
    p = mm.Problem(
        mm.FloatVar([0] * 4, [1] * 4, name="capacity"),
        objectives=lambda x: np.r_[x.mean(), (1 - x) ** 2],
    )
    model = mm.MOEAD(5, 20, n_neighbors=4, seed=7)
    model.solve(p)
    np.testing.assert_allclose(model.weights.sum(axis=1), 1)
    np.testing.assert_array_equal(model.neighbors[:, 0], np.arange(20))
    assert np.all(model.ideal <= model.pop.get_objectives())
    with pytest.raises(ValueError):
        mm.MOEAD(5, 20, n_neighbors=21)


def test_seed_override_and_reuse_on_different_problem():
    model = mm.NSGA2(3, 8, seed=4)
    model.solve(printing_problem(), seed=17)
    solutions = model.pop.get_solutions()
    model.solve(location_problem())
    model.solve(printing_problem(), seed=17)
    np.testing.assert_array_equal(model.pop.get_solutions(), solutions)
    other = mm.NSGA2(3, 8, seed=17)
    other.solve(printing_problem())
    np.testing.assert_array_equal(other.pop.get_solutions(), solutions)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_mixed_directions_match_negation(algorithm):
    mixed = mm.Problem(mm.FloatVar(), directions=("min", "max"), objectives=lambda x: (x[0] ** 2, x[0]))
    manual = mm.Problem(mm.FloatVar(), objectives=lambda x: (x[0] ** 2, -x[0]))
    left, right = [algorithm(epoch=3, pop_size=12, seed=17, save_history=True) for _ in range(2)]
    left.solve(mixed)
    right.solve(manual)
    np.testing.assert_array_equal(left.pop.get_solutions(), right.pop.get_solutions())
    np.testing.assert_array_equal(left.pop.get_costs(), right.pop.get_objectives())
    np.testing.assert_array_equal(left.history[-1] * [1, -1], right.history[-1])
    for a in left.best_front:
        np.testing.assert_array_equal(a.objectives, mixed.objectives(a.solution))


@pytest.mark.parametrize("directions", [("min",), ("min", "bad"), ("min", "min", "max")])
def test_invalid_directions(directions):
    with pytest.raises(ValueError):
        mm.Problem(mm.FloatVar(), directions=directions, n_objs=2)
