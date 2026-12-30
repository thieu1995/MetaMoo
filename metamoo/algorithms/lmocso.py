"""Large-scale multiobjective competitive swarm optimizer."""

import numpy as np

from metamoo.algorithms.cmopso import CompetitiveSwarm
from metamoo.algorithms.rvea import apd_survivors
from metamoo.core.prototype import Population
from metamoo.utils.distance import shifted_distances
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import normalize


def accelerate(x, v, target, r, s):
    speed = r * v + s * (target - x)
    return x + speed + r * (speed - v), speed


class LMOCSO(CompetitiveSwarm):
    def __init__(self, *args, ref_dirs=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ref_dirs = ref_dirs

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.vectors = simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs)
        self.filter_swarm(self.pop.agents, self.velocities, 0)

    def filter_swarm(self, pool, v, epoch):
        first = np.array(rank_agents(pool, limit=1)[0])
        penalty = self.problem.n_objs * (epoch / self.epoch) ** 2
        f = Population(pool).get_costs()[first]
        self.select(pool, v, first[apd_survivors(f, self.vectors, penalty)])

    def compete(self):
        d = shifted_distances(normalize(self.pop.get_costs()))
        np.fill_diagonal(d, np.inf)
        score = d.min(axis=1)
        if len(score) == 1:
            return np.array([[0], [0]])
        a, b = self.generator.permutation(len(score))[: 2 * (len(score) // 2)].reshape(2, -1)
        win = score[a] >= score[b]
        return np.where(win, b, a), np.where(win, a, b)

    def evolve(self, epoch):
        loser, winner = self.compete()
        x, v = self.pop.get_solutions(), self.velocities
        r, s = self.generator.random((2, len(loser), 1))
        y, w = accelerate(x[loser], v[loser], x[winner], r, s)
        children = self.make_agents(self.mutator.batch(np.vstack((y, x[winner]))))
        self.filter_swarm(self.pop.agents + children, np.vstack((v, w, v[winner])), epoch)
