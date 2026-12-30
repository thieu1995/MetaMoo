import numpy as np

from metamoo import EMCMO
from metamoo.algorithms.emcmo import transfer_score
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.core.prototype import Agent


def test_normalized_survival_for_nonstandard_counts():
    parents = [Agent(np.zeros(1), objectives=np.array([i, i])) for i in (1, 2, 3, 4)]
    children = [Agent(np.zeros(1), objectives=np.array([0, 0]))]
    assert transfer_score(parents, children, False) == -0.25
    children[0].objectives[:] = 10
    assert transfer_score(parents, children, False) == 1


def test_warmup_and_odd_evaluation_count():
    opt = EMCMO(8, 13, warmup=0.5, seed=9)
    opt.solve(get_zdt1_problem())
    assert len(opt.transfer_scores) == 5 and opt.nfe_counter == 130
    assert np.max(np.abs(opt.transfer_scores)) <= 1
