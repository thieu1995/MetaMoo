import numpy as np
import pytest
import metamoo as mm
from metamoo.utils.pareto import non_dominated_sorting
from metamoo.utils.ref_point import generate_reference_points, associate_with_reference_points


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
