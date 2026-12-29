"""Optional checks with the benchmark requirements installed."""

import numpy as np
from run import Case, metrics, run_pair


def test_metrics_and_hv_box():
    reference = np.array([[0.0, 1.0], [1.0, 0.0]])
    hv, igd, mean = metrics(np.array([[0.0, 1.0], [2.0, 0.0]]), reference)
    np.testing.assert_allclose([hv, igd, mean], [0.11, 0.5, 0.5])
    np.testing.assert_allclose(metrics(reference, reference), [0.21, 0, 0])


def test_shared_backend_and_encoding():
    for name in ("DTLZ2", "ZDT5", "DTLZ1"):
        p = Case(name)
        x = np.array([p.xl, p.xu])
        np.testing.assert_allclose(p.evaluate(x), [p.single(row) for row in x])


def test_paired_budget_and_replay():
    for name, algo, gens in [("ZDT1", "NSGA2", 3), ("DTLZ2", "DynamicNSGA2", 9)]:
        first = run_pair(name, algo, 1, gens)
        second = run_pair(name, algo, 1, gens)
        assert [row[3] for row, _ in first] == ["pymoo", "MetaMoo"]
        for (row, front), (repeat, other) in zip(first, second):
            assert row[4] == 36 * gens
            assert row[:-1] == repeat[:-1]
            np.testing.assert_allclose(front, other)


def test_exact_wilcoxon_ties_and_holm():
    from compare import holm, signed_rank
    from scipy.stats import wilcoxon

    assert signed_rank([0, 0, 0]) == (0, 0, 0, 1)
    assert signed_rank([1, 1, 1, 0]) == (3, 0, 1, 0.25)
    assert signed_rank([-1, -1, -1, 0]) == (3, 0, -1, 0.25)
    d = np.array([1, 2, -3, 4, 5, 6, 7, -8, 9, 10])
    _, w, _, p = signed_rank(d)
    ref = wilcoxon(d, method="exact")
    np.testing.assert_allclose([w, p], [ref.statistic, ref.pvalue])
    np.testing.assert_allclose(holm([0.04, 0.01, 0.03, 1]), [0.09, 0.04, 0.09, 1])


def test_many_geometry_and_measurement():
    from release import measure, problem_for, score

    for m in (5, 8, 10, 15):
        problem = problem_for(f"DTLZ2-{m}")
        assert problem.directions.shape == (36, m)
        assert problem.reference.shape == (1000, m)
        np.testing.assert_allclose(np.linalg.norm(problem.reference, axis=1), 1)
        for label in ("MetaMoo", "pymoo"):
            row, _ = measure(f"DTLZ2-{m}", "NSGA3", 3, 0, label)
            assert row[4] == 108
    ref = np.eye(5)
    assert score(np.full((1, 5), 2.0), ref)[0] == 0
    np.testing.assert_allclose(score(np.zeros((1, 5)), ref)[0], 1.1**5)
    assert score(ref, ref) == score(ref, ref)
