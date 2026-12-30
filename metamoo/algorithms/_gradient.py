"""Bound-aware numerical differentiation for continuous optimizers."""

import numpy as np

from metamoo.core.space import FloatVar


def jacobian(solver, agent, step=1e-6):
    """Differentiate minimized costs or active inequality residuals, one probe per free variable."""
    p = solver.problem
    if any(type(b) is not FloatVar for b in p.bounds):
        raise ValueError("Numerical differentiation requires real variables")
    x = agent.solution
    width = p.ub - p.lb
    delta = np.minimum(np.maximum(1, width) * step, np.maximum(p.ub - x, x - p.lb))
    delta = np.where(p.ub - x >= delta, delta, -delta)
    columns = np.flatnonzero(delta)
    if agent.cv > 0:
        active = agent.violations > 0

        def values(a):
            return a.violations[active]
    else:

        def values(a):
            return a.costs

    base = values(agent)
    result = np.zeros((len(base), len(x)))
    for start in range(0, len(columns), 64):
        idx = columns[start : start + 64]
        trial = np.tile(x, (len(idx), 1))
        trial[np.arange(len(idx)), idx] += delta[idx]
        probes = solver.make_agents(trial)
        result[:, idx] = (np.array([values(a) for a in probes]) - base).T / delta[idx]
    return result


def conjugate(g, previous, direction):
    """Restart when the previous gradient vanishes or conjugacy loses descent."""
    if previous is not None and previous @ previous > 1e-30:
        d = -g + (g @ g) / (previous @ previous) * direction
        if g @ d < 0:
            return d
    return -g
