"""Fuzzy decision variables framework (Yang et al.)."""

import numpy as np

from metamoo.algorithms._reduced import AlternatingSearch
from metamoo.algorithms.cmopso import CMOPSO
from metamoo.algorithms.lmocso import LMOCSO
from metamoo.algorithms.moead import MOEAD
from metamoo.algorithms.nsga2 import NSGA2
from metamoo.algorithms.nsga3 import NSGA3
from metamoo.core.repairer import Repairer


class FuzzyRepair(Repairer):
    def __init__(self, repair, lb, ub, places):
        self.repair, self.lb, self.width, self.places = repair, lb, ub - lb, places

    def do(self, agent):
        agent = self.repair.do(agent)
        step = self.width * 10.0 ** (-self.places)
        ratio = (agent.solution - self.lb) / np.where(step > 0, step, 1)
        agent.solution = self.lb + np.floor(ratio + 0.5) * step
        return agent


class FDV(AlternatingSearch):
    """Use increasingly fine normalized decimal grids during the first part of search."""

    engines = {"nsga2": NSGA2, "nsga3": NSGA3, "moead": MOEAD, "cmopso": CMOPSO, "lmocso": LMOCSO}

    def __init__(self, epoch, pop_size, *, rate=0.8, acceleration=0.4, base="lmocso", **kwargs):
        if (
            base not in self.engines
            or not 0 <= rate <= 1
            or not np.isfinite(acceleration)
            or acceleration <= 0
        ):
            raise ValueError("Check base, rate in [0,1] and positive acceleration")
        super().__init__(epoch, pop_size, base=base, **kwargs)
        self.rate = rate
        stages = int(np.sqrt(2 * rate) / np.sqrt(acceleration))
        i = np.arange(1, min(stages, 15) + 1)
        self.thresholds = (stages * i - 0.5 * i * i) * acceleration

    def evolve(self, epoch):
        progress = epoch / (self.epoch + 1)
        places = 1 + np.searchsorted(self.thresholds, progress)
        if progress <= self.rate and places <= 15:
            self.outer.repairer = FuzzyRepair(self.repairer, self.problem.lb, self.problem.ub, places)
            self.outer._default_repair = False
        else:
            self.outer.repairer = self.repairer
            self.outer._default_repair = self._default_repair
        self.normal(epoch)
