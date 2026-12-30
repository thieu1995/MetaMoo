"""Mix angular neighbours and elite differential trials in two tasks."""

import numpy as np

from metamoo.algorithms.mtcmo import MTCMO
from metamoo.core.prototype import Population
from metamoo.utils.selection import angles


def neighbors(f, ideal, count=10):
    distance = angles(f - ideal, f - ideal)
    np.fill_diagonal(distance, np.inf)
    return distance.argsort(axis=1)[:, : min(len(f) - 1, count)]


class IMTCMO(MTCMO):
    """Improved multitasking with two complementary DE strategies."""

    min_population = 3

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.ideals = [p.get_costs().min(0) for p in (self.pop, self.helper)]

    def trials(self, pop, scores, ideal):
        n, rng = self.pop_size, self.generator
        x = pop.get_solutions()
        near = neighbors(pop.get_costs(), ideal)
        targets = rng.permutation(n)
        elite = scores.argsort()[: max(2, round(0.1 * n))]
        diff = []
        for j, i in enumerate(targets):
            local = j < n // 2
            a, b = rng.choice(near[i] if local else np.delete(np.arange(n), i), 2, replace=False)
            step = x[a] - x[b]
            if not local:
                step += x[rng.choice(elite)] - x[i]
            diff.append(step)
        scale = rng.choice([0.6, 0.8, 1.0], (n, 1))
        cr = rng.choice([0.1, 0.2, 1.0], (n, 1))
        trial = x[targets] + scale * np.asarray(diff) * (rng.random(x.shape) < cr)
        new = self.make_agents(self.mutator.batch(trial))
        np.minimum(ideal, Population(new).get_costs().min(0), out=ideal)
        return new

    def offspring_tasks(self):
        return self.trials(self.pop, self.primary_scores, self.ideals[0]), self.trials(
            self.helper, self.helper_scores, self.ideals[1]
        )
