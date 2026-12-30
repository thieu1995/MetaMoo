"""Steady-state and generational evolution (Jiang and Yang)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import strength_selection, tournaments
from metamoo.algorithms.dnsga2 import DynamicEnvironment
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population
from metamoo.utils.selection import unit


class SGEA(DynamicEnvironment, GeneticOptimizer):
    """Use archive displacement to respond to environmental change."""

    def select(self, agents):
        self.pop, self.scores = strength_selection(agents, self.pop_size, [a.cv for a in agents])
        self.archive = [a for a, s in zip(self.pop.agents, self.scores) if s < 1]

    def post_initialization_hook(self):
        self.select(self.pop.agents)
        self.centroid = Population(self.archive).get_solutions().mean(0)

    def respond(self):
        n = self.pop_size
        f = self.pop.get_costs()
        d = cdist(f, f)
        np.fill_diagonal(d, np.inf)
        keep = SPEA2.survivors(np.zeros(n), d, n // 2)
        x = self.pop.get_solutions()
        anchors = self.make_agents(x[keep])
        center = Population(self.archive).get_solutions().mean(0)
        step = np.linalg.norm(center - self.centroid)
        self.centroid = center
        elite = Population(self.find_extreme_points(anchors)).get_solutions().mean(0)
        direction = unit(elite - x[keep].mean(0))
        rest = x[np.setdiff1d(np.arange(n), keep)]
        noise = self.generator.normal(size=rest.shape) / (2 * np.sqrt(rest.shape[1]))
        self.select(anchors + self.make_agents(rest + step * (direction + noise)))

    def evolve(self, epoch):
        if self.detect(epoch):
            self.respond()
        elite = self.pop.agents.copy()
        for _ in range(self.pop_size):
            i, j = tournaments(self.generator, self.scores, 2)
            partner = (
                self.pop.agents[j]
                if self.generator.random() < 0.5
                else self.archive[self.generator.integers(len(self.archive))]
            )
            child = self.offspring([self.pop.agents[i], partner])
            self.select(self.pop.agents + [child])
        self.select(self.pop.agents + elite)
