import numpy as np
import pytest

import metamoo as mm
from metamoo.core.benchmark import get_simple_problem, get_zdt1_problem


def interactive(**kwargs):
    return mm.IMOPSO(leader_selector=lambda agents: agents[:2], **kwargs)


ALGORITHMS = [mm.MOEAD, mm.SPEA2, mm.NSGA1, mm.NSGA2, mm.NSGA3, mm.MOPSO, mm.MOGWO, interactive]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("factory", [get_zdt1_problem, get_simple_problem])
def test_run(algorithm, factory):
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


def test_moead_dtlz2():
    from metamoo.core.benchmark import get_dtlz2_problem

    p = get_dtlz2_problem(5)
    assert np.linalg.norm(p.objectives(np.full(14, 0.5))) == pytest.approx(1)
    model = mm.MOEAD(5, 20, n_neighbors=4, seed=7)
    model.solve(p)
    np.testing.assert_allclose(model.weights.sum(axis=1), 1)
    np.testing.assert_array_equal(model.neighbors[:, 0], np.arange(20))
    assert np.all(model.ideal <= model.pop.get_objectives())
    with pytest.raises(ValueError):
        mm.MOEAD(5, 20, n_neighbors=21)


def test_seed_override_and_reuse_on_different_problem():
    model = mm.NSGA2(3, 8, seed=4)
    model.solve(get_zdt1_problem(), seed=17)
    solutions = model.pop.get_solutions()
    model.solve(get_simple_problem())
    model.solve(get_zdt1_problem(), seed=17)
    np.testing.assert_array_equal(model.pop.get_solutions(), solutions)
    other = mm.NSGA2(3, 8, seed=17)
    other.solve(get_zdt1_problem())
    np.testing.assert_array_equal(other.pop.get_solutions(), solutions)
