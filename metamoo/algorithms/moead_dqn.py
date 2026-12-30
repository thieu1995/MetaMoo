"""Deep Q learning for operator selection (Tian et al., 2023)."""

from collections import deque

import numpy as np

from metamoo.algorithms.moead_dra import MOEADDRA
from metamoo.core.crossover import SBXCrossover
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Agent
from metamoo.utils.network import DenseNetwork


class ReplayPolicy:
    """Four actions, a delayed target and a rolling maximum per action."""

    def __init__(self, inputs, rng, hidden, lr, batch_size, capacity, discount, period, window):
        self.network = DenseNetwork((inputs, *hidden, 4), rng, lr)
        self.target = self.network.snapshot()
        self.memory = deque(maxlen=capacity)
        self.recent = deque(maxlen=window)
        self.batch_size, self.discount, self.period = batch_size, discount, period
        self.rng = rng

    def choose(self, state):
        used = {item[1] for item in self.memory}
        for i in range(4):
            if i not in used:
                return i
        values = self.network.predict(state)
        weights = values - min(values.min(), 0) + 1e-8
        return self.rng.choice(4, p=weights / weights.sum())

    def remember(self, state, op, improvement, next_state):
        self.recent.append((op, improvement))
        reward = max(r for a, r in self.recent if a == op)
        self.memory.append((state, op, reward, next_state))
        if len(self.memory) < self.batch_size:
            return
        batch = self.rng.choice(len(self.memory), self.batch_size, replace=False)
        states, actions, rewards, after = map(np.asarray, zip(*(self.memory[j] for j in batch)))
        q_next = self.network.predict(after, self.target).max(axis=1)
        self.network.train(states, rewards + self.discount * q_next, actions)
        if self.network.steps % self.period == 0:
            self.target = self.network.snapshot()


class MOEADDQN(MOEADDRA):
    """Decomposition with online deep Q-learning of operator values."""

    def __init__(
        self,
        epoch,
        pop_size,
        *,
        n_neighbors=None,
        max_replacements=2,
        hidden=(128, 256, 128, 64, 32),
        lr=0.01,
        batch_size=16,
        capacity=512,
        discount=0.9,
        target_period=10,
        **kwargs,
    ):
        if n_neighbors is None:
            n_neighbors = min(20, pop_size)
        if n_neighbors < 5:
            raise ValueError("Need four donors and a target")
        super().__init__(
            epoch, pop_size, n_neighbors=n_neighbors, max_replacements=max_replacements, **kwargs
        )
        if (
            any(not isinstance(i, int) or i < 1 for i in (batch_size, capacity, target_period))
            or not 0 <= discount <= 1
            or capacity < max(4, batch_size)
        ):
            raise ValueError("Invalid replay settings")
        self.settings = (tuple(hidden), lr, batch_size, capacity, discount, target_period, pop_size)

    def post_initialization_hook(self):
        super().post_initialization_hook()
        m = self.pop.get_solutions().shape[1] + self.problem.n_objs
        self.policy = ReplayPolicy(m, self.generator, *self.settings)
        self.uses = np.zeros(4, int)
        if self._auto_variation is not None:
            self.crossover = SBXCrossover(self.problem.lb, self.problem.ub, 1.0, 20, self.generator)
        if not self.custom_mutation:
            self.mutator = PolynomialMutator(
                self.problem.lb, self.problem.ub, self.mutation_rate, self.eta, self.generator
            )

    def generate(self, i, indices, op, epoch):
        target = self.pop.agents[i]
        x = target.solution
        mates = [self.pop.agents[j] for j in indices[indices != i][:4]]
        a, b, c, d = [p.solution for p in mates]
        if op == 0:
            z = self.crossover.do([target, mates[0]]).solution
        elif op == 1:
            r, s = self.generator.random(2)
            factor = r * (1 - max(s, 1e-12) ** (-((1 - epoch / self.epoch) ** 0.7)))
            z = x + factor * (x - a)
        else:
            direction = a - b + (c - d if op == 3 else 0)
            z = np.where(self.generator.random(len(x)) < self.cr, x + self.scale * direction, x)
        return self.make_agent(self.mutator.do(Agent(z)).solution)

    def replacements(self, child, indices):
        improve = self.scalarize(child.costs, indices) < self.scalarize(self.costs[indices], indices)
        return indices[improve][: self.max_replacements]

    def evolve(self, epoch):
        children = []
        for i in self.subproblems(epoch):
            state = np.r_[self.pop.agents[i].solution, self.weights[i]]
            op = self.policy.choose(state)
            self.uses[op] += 1
            child = self.generate(i, self.mating_pool(i), op, epoch)
            self.ideal = np.minimum(self.ideal, child.costs)
            indices = self.generator.permutation(self.neighbors[i])
            old = self.scalarize(self.costs[indices], indices)
            self.offer(child, indices)
            new = self.scalarize(self.costs[indices], indices)
            improvement = ((old - new) / np.maximum(old, 1e-12)).sum()
            self.policy.remember(state, op, improvement, np.r_[child.solution, self.weights[i]])
            children.append(child)
        self.update_archive(children)
