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
