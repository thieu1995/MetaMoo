import numpy as np

from metamoo.algorithms.hype import hype_scores
from metamoo.utils.volume import hypervolume


def test_exclusive_and_shared_slabs():
    x = np.array([[1.0, 0], [0, 1]])
    ref = np.array([2, 2])
    np.testing.assert_allclose(hype_scores(x, ref, 1, None, 0), [1, 1])
    scores = hype_scores(x, ref, 2, None, 0)
    np.testing.assert_allclose(scores, [1.5, 1.5])
    assert scores.sum() == hypervolume(x, ref)


def test_sampled_sharing_and_repeatability():
    x = np.zeros((3, 4))
    scores = hype_scores(x, np.ones(4), 3, np.random.default_rng(4), 1200)
    np.testing.assert_allclose(scores, 1 / 3)
    assert not hype_scores(x, np.ones(4), 1, np.random.default_rng(4), 1200).any()
