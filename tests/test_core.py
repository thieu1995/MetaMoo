import numpy as np
import pytest

import metamoo as mm
from metamoo.utils.pareto import non_dominated_sorting
from metamoo.utils.ref_point import associate_with_reference_points, generate_reference_points


def test_fronts():
    agents = [mm.Agent(objectives=x) for x in [[0, 2], [1, 1], [2, 0], [2, 2], [1, 1], [3, 3]]]
    indices, _ = non_dominated_sorting(agents)
    assert indices == [[0, 1, 2, 4], [3], [5]]
    assert mm.Nsga2Selector().do(agents, indices, 2) == [agents[0], agents[2]]
    assert len(mm.TournamentSelector().do(agents, indices, 3)) == 3
    assert non_dominated_sorting([]) == ([], [])


def test_niching():
    points = generate_reference_points(4, 3)
    assert points.shape == (20, 4)
    np.testing.assert_allclose(points.sum(axis=1), 1)
    _, d = associate_with_reference_points(np.vstack([points, np.zeros(4)]), points)
    np.testing.assert_allclose(d, 0, atol=1e-14)
    agents = [mm.Agent(objectives=[0] * 4) for _ in range(10)]
    assert len(set(mm.Nsga3Selector().do(agents, [range(10)], 8, points))) == 8


@pytest.mark.parametrize("bad", [1, [1], [0, np.nan], [[1, 2]]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        mm.Problem(mm.FloatVar(), objectives=lambda x: bad).generate_agent()


@pytest.mark.parametrize(
    "cls", [mm.ArithmeticCrossover, mm.OnePointCrossover, mm.UniformCrossover, mm.MultiPointsCrossover]
)
def test_parent_ownership(cls):
    agents = [mm.Agent(np.array([1, 2])), mm.Agent(np.array([3, 4]))]
    child = cls(crossover_rate=0).do(agents)
    child.solution[:] = 99
    assert all(99 not in a.solution for a in agents)


def test_repairs():
    a = mm.Agent(np.array([3.0, 4.0]))
    assert np.array_equal(
        mm.GaussianRandomRepair(loc=0.5, scale=0, lb=[0, 0], ub=[1, 1]).do(a).solution, [0.5, 0.5]
    )
    assert np.array_equal(mm.CircularRepair([0, 0], [0, 0.5]).do(a).solution, [0, 0.5])
    var = mm.PermutationVar(["a", "b", "c"])
    assert var.decode(var.encode(["b", "c", "a"])) == ["b", "c", "a"]


@pytest.mark.parametrize(
    "variable",
    [
        mm.FloatVar(),
        mm.IntegerVar(-2, 6),
        mm.BinaryVar(8),
        mm.BoolVar(6),
        mm.TransferBinaryVar(8, all_zeros=False),
        mm.TransferBoolVar(8),
        mm.PermutationVar(["blue", "red", "gold"]),
        mm.StringVar(["a", "b"]),
        mm.MixedSetVar([["green", 1], [0, "large"]]),
    ],
)
def test_encoding(variable):
    variable.seed = 42
    original = variable.generate()
    encoded = variable.encode(original)
    decoded = variable.decode(encoded)
    np.testing.assert_array_equal(variable.encode(decoded), encoded)
    variable.seed = 42
    np.testing.assert_array_equal(variable.encode(variable.generate()), encoded)


@pytest.mark.parametrize("mutator", [mm.ScrambleMutator, mm.InversionMutator, mm.SwapMutator])
def test_permutation_mutation(mutator):
    agent = mm.Agent(np.arange(8))
    op = mutator(mutation_rate=1, seed=13)
    for _ in range(20):
        op.do(agent)
        np.testing.assert_array_equal(np.sort(agent.solution), np.arange(8))


def test_configurable_example_problem_dimensions():
    from metamoo.core.benchmark import get_dtlz2_problem

    problem = get_dtlz2_problem(n_objs=5)
    assert problem.n_dims == 14
    values = problem.objectives(np.full(problem.n_dims, 0.5))
    assert len(values) == 5
    assert np.linalg.norm(values) == pytest.approx(1)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_reference_geometry_on_large_dense_matrices():
    """Exercise matrix products large enough for Accelerate's blocked kernel."""
    from metamoo.utils.selection import angles

    rng = np.random.default_rng(19)
    points = rng.random((32, 6))
    rays = rng.random((24, 6))
    normalized = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    projections = np.einsum("ij,kj->ik", points, normalized)
    cosines = projections / np.linalg.norm(points, axis=1, keepdims=True)
    np.testing.assert_allclose(angles(points, rays), np.arccos(cosines), atol=1e-13)

    ids, distances = associate_with_reference_points(points, rays)
    residuals = points[:, None, :] - projections[:, :, None] * normalized
    expected = np.linalg.norm(residuals, axis=2)
    np.testing.assert_array_equal(ids, expected.argmin(axis=1))
    np.testing.assert_allclose(distances, expected.min(axis=1), atol=1e-13)
