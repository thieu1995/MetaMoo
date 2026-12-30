"""Pareto set learning with a binary RBM and a denoising network."""

import numpy as np
from scipy.special import expit

from metamoo.algorithms.sparseea import SparseEA
from metamoo.core.crossover import SBXCrossover
from metamoo.utils.kriging import latin_design
from metamoo.utils.network import DenseNetwork


def swap(a, b, rng):
    return np.where(rng.random(a.shape) < 0.5, a, b)


def latent_masks(mask, a, b, width, steps, rng):
    free = mask.any(0) & ~mask.all(0)
    result = mask[a].copy()
    if not free.any():
        return result
    x = mask[:, free].astype(float)
    w = rng.normal(0, 0.1, (x.shape[1], width))
    visible = np.zeros(x.shape[1])
    hidden = np.zeros(width)

    def sample(p):
        return (rng.random(p.shape) < p).astype(float)

    for _ in range(steps):
        p = expit(np.dot(x, w) + hidden)
        reconstruction = sample(expit(np.dot(sample(p), w.T) + visible))
        q = expit(np.dot(reconstruction, w) + hidden)
        w += 0.1 * (np.dot(x.T, p) - np.dot(reconstruction.T, q)) / len(x)
        visible += 0.1 * (x - reconstruction).mean(0)
        hidden += 0.1 * (p - q).mean(0)
    code = sample(expit(np.dot(x, w) + hidden))
    result[:, free] = sample(expit(np.dot(swap(code[a], code[b], rng), w.T) + visible))
    return result


class MOEAPSL(SparseEA):
    def __init__(self, epoch, pop_size, *, training=10, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(training, int) or training < 1:
            raise ValueError("training must be a positive integer")
        self.training = training

    def initialization(self):
        self.setup_sparse()
        x = latin_design(self.pop_size, self.problem.lb, self.problem.ub, self.generator)
        x[:, self.binary] = 1
        mask = latin_design(self.pop_size, np.zeros(x.shape[1]), np.ones(x.shape[1]), self.generator) > 0.5
        agents = self.make_agents(x * mask)
        self.single = {}
        self.keep(agents, dict(zip(agents, zip(x, mask))), 0)
        self.rho = 0.5

    def latent_values(self, a, b, width):
        rng = self.generator
        lower = self.problem.lb
        span = self.problem.ub - lower
        x = (self.values - lower) / np.where(span > 0, span, 1)
        net = DenseNetwork([x.shape[1], width, x.shape[1]], rng)
        for _ in range(self.training):
            net.train(x * (rng.random(x.shape) > 0.5), x)
        latent = net.forward(x)[1]
        cross = SBXCrossover(np.zeros(width), np.maximum(latent.max(0), 1e-8), crossover_rate=1, eta=20)
        cross.generator = rng
        z = cross.batch(latent[a], latent[b])
        return lower + span * np.clip(np.dot(z, net.params[-2]) + net.params[-1], 0, 1)

    def evolve(self, epoch):
        rng = self.generator
        a, b = self.mating()
        active = rng.random(len(a)) < self.rho
        mask = swap(self.mask[a], self.mask[b], rng)
        dec = self.crossover.batch(self.values[a], self.values[b])
        if active.any():
            variable = self.mask.any(0) & ~self.mask.all(0)
            freq = self.mask[:, variable].mean(0)
            width = max(1, min(len(a), int((rng.random(len(freq)) < freq).sum())))
            first, second = a[active], b[active]
            mask[active] = latent_masks(self.mask, first, second, width, self.training, rng)
            if not self.binary.all():
                dec[active] = self.latent_values(first, second, width)
        mask ^= rng.random(mask.shape) < 1 / mask.shape[1]
        dec = self.mutator.batch(dec)
        dec[:, self.binary] = 1
        kids = self.make_agents(dec * mask)
        genes = dict(zip(self.pop.agents, zip(self.values, self.mask)))
        genes.update(zip(kids, zip(dec, mask)))
        self.keep(self.pop.agents + kids, genes, epoch)
        kept = set(self.pop.agents)
        success = np.array([a in kept for a in kids])
        if success.any():
            self.rho = 0.5 * (self.rho + np.clip(active[success].mean(), 0.1, 0.9))
