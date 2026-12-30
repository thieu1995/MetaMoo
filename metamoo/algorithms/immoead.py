"""Inverse-model decomposition search (Farias and Araujo)."""

import numpy as np

from metamoo.algorithms.immoea import IMMOEA
from metamoo.algorithms.moead import MOEAD
from metamoo.utils.clustering import kmeans
from metamoo.utils.ref_point import simplex_design


class IMMOEAD(IMMOEA, MOEAD):
    """Generate by inverse models and replace locally by decomposition."""

    batch_variation = True

    def __init__(self, epoch, pop_size, *, n_neighbors=None, **kwargs):
        if n_neighbors is None:
            n_neighbors = max(2, (pop_size + 9) // 10)
        super().__init__(epoch, pop_size, n_neighbors=n_neighbors, **kwargs)

    def initial_weights(self):
        return simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs)

    def post_initialization_hook(self):
        MOEAD.post_initialization_hook(self)

    def evolve(self, epoch):
        labels, _ = kmeans(self.costs, self.groups, self.generator)
        children = self.generate(labels)
        self.ideal = np.minimum(self.ideal, np.min([a.costs for a in children], axis=0))
        for child in children:
            i = self.scalarize(child.costs, np.arange(self.pop_size)).argmin()
            self.offer(child, self.neighbors[i])
        self.update_archive(children)
