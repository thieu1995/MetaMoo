import numpy as np

from metamoo.algorithms.remo import partition, relations


def test_degenerate_partition_and_pair_balance():
    x = np.ones((8, 2))
    labels = partition(x, x[:2])
    assert labels.sum() == 4
    pairs, targets = relations(np.arange(8)[:, None], labels, np.random.default_rng(2))
    np.testing.assert_array_equal(targets.sum(0), [16, 16, 16])
    assert np.all(pairs[:, 0] != pairs[:, 1])
    assert np.all(pairs[targets[:, 2] > 0, 0] < 4)
