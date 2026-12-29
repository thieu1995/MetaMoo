"""Check optimized kernels against independent, small, scalar references."""

import numpy as np
import pytest

import metamoo as mm
from metamoo.utils.pareto import front_indices


@pytest.mark.parametrize("dims", [2, 3, 5, 8, 10, 15])
def test_ranks_and_cutoff(dims):
    rng = np.random.default_rng(4)
    values = rng.integers(0, 4, (80, dims))
    values[4:9] = values[0]
    todo = list(range(len(values)))
    fronts = []
    while todo:
        front = [
            i
            for i in todo
            if not any(np.all(values[j] <= values[i]) and np.any(values[j] < values[i]) for j in todo)
        ]
        todo = [i for i in todo if i not in front]
        fronts.append(front)
    assert front_indices(values) == fronts
    assert front_indices(values, limit=1) == fronts[:1]
    assert front_indices(values, limit=0) == []


@pytest.mark.parametrize(
    "algorithm",
    [
        mm.NSGA1,
        mm.NSGA2,
        mm.NSGA3,
        mm.NSDE,
        mm.GDE3,
        mm.NSDER,
        mm.SPEA2,
        mm.SPEA2Plus,
        mm.MOPSO,
        mm.MOGWO,
        mm.AGEMOEA2,
        mm.MOEAD,
    ],
)
def test_batch_and_scalar_equivalent(algorithm):
    calls = []

    def batch(x):
        calls.append(len(x))
        return np.column_stack([x[:, 0], x[:, 1] ** 2])

    bounds = mm.FloatVar([0.0, 0.0], [1.0, 1.0])
    solver = algorithm(4, 12, seed=42, save_history=True)
    solver.solve(mm.Problem(bounds, directions=("min", "max"), objectives=lambda x: (x[0], x[1] ** 2)))
    expected = solver.pop.get_solutions()
    solver.solve(mm.Problem(bounds, directions=("min", "max"), objectives_batch=batch))
    np.testing.assert_array_equal(solver.pop.get_solutions(), expected)
    assert solver.nfe_counter == sum(calls) == 60
    assert calls == ([12] + [1] * 48 if algorithm is mm.MOEAD else [12] * 5)


@pytest.mark.parametrize(
    "bad", [np.ones(2), np.ones((3, 1)), np.ones((1, 2)), np.full((3, 2), np.nan), np.ones((3, 3))]
)
def test_batch_validation(bad):
    with pytest.raises(ValueError):
        mm.Problem(mm.FloatVar(), n_objs=2, objectives_batch=lambda x: bad).generate_population(3)


def test_bounded_operators():
    a, b = np.array([0.0, 1.0, 2.0]), np.array([1.0, 1.0, 9.0])
    parents = [mm.Agent(a.copy()), mm.Agent(b.copy())]
    crossover = mm.SBXCrossover(a, b, seed=2)
    mutation = mm.PolynomialMutator(a, b, 1, seed=1)
    for _ in range(30):
        child = mutation.do(crossover.do(parents))
        assert np.all((a <= child.solution) & (child.solution <= b))
    np.testing.assert_array_equal(parents[0].solution, a)
    np.testing.assert_array_equal(parents[1].solution, b)
    np.testing.assert_array_equal(mm.SBXCrossover(a, b, 0).do(parents).solution, a)
    np.testing.assert_array_equal(mm.PolynomialMutator(a, b, 0).batch([a, b]), [a, b])
    for cls in (mm.SBXCrossover, mm.PolynomialMutator):
        with pytest.raises(ValueError):
            cls(a, b, eta=0)
        with pytest.raises(ValueError):
            cls(b, a)


def test_donors_and_masks():
    for n in (4, 5, 100):
        solver = mm.NSDE(1, n, cr=0, seed=42)
        indices = np.vstack([np.arange(n), solver.donor_indices(n)])
        assert np.all((indices >= 0) & (indices < n))
        assert np.all(np.diff(np.sort(indices, axis=0), axis=0) > 0)
        values = np.random.default_rng(4).random((n, 8))
        assert (np.count_nonzero(solver.trials(values) != values, axis=1) == 1).all()


def test_spea2_exact_truncation():
    rng = np.random.default_rng(321)
    for n in range(4, 30):
        x = rng.integers(0, 10, n)
        values = np.column_stack([x, 10 - x])
        scores, distances = mm.SPEA2.fitness(values)
        keep = list(range(n))
        while len(keep) > 3:
            worst = min(keep, key=lambda i: sorted(distances[i, keep]))
            keep.remove(worst)
        assert mm.SPEA2.survivors(scores, distances, 3) == keep


@pytest.mark.parametrize("algorithm", [mm.NSGA3, mm.NSDER])
def test_many_directions(algorithm):
    problem = mm.Problem(mm.FloatVar(), objectives_batch=lambda x: np.tile(x, (1, 15)))
    model = algorithm(2, 20, seed=0)
    model.solve(problem)
    assert len(model.ref_points) <= 100
    model = algorithm(2, 20, ref_dirs=2 * np.eye(15), seed=0)
    model.solve(problem)
    np.testing.assert_array_equal(model.ref_points, np.eye(15))
    with pytest.raises(ValueError):
        algorithm(2, 20, ref_dirs=np.eye(3)).solve(problem)


def test_age_nearly_singular_intercepts():
    from metamoo.algorithms.age2 import geometry

    # Near-axis points on a strongly biased front can produce a 1e-200 intercept.
    values = np.array([[1e-200, 1e-230, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0.1]])
    with np.errstate(over="raise", invalid="raise"):
        _, scale, _, p = geometry(values)
    np.testing.assert_array_equal(scale, np.ones(3))
    assert np.isfinite(p)
