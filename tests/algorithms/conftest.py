"""Small application models shared by optimizer tests."""

import numpy as np
import pytest

from metamoo import FloatVar, Problem


@pytest.fixture
def capacity_problem():
    """Trade server rental cost against unmet demand over 30 time slots."""
    demand = np.linspace(0.25, 1.0, 30)

    def objectives(x):
        return x.mean(), np.mean(np.maximum(demand - x, 0) ** 2)

    return Problem(FloatVar(np.zeros(30), np.ones(30), name="reserved"), objectives=objectives)


@pytest.fixture
def make_service_problem():
    """Vary the number of service goals independently of the queues per service."""

    def build(services=2, queues=6):
        def objectives(x):
            allocation = x.reshape(services, queues)
            deficits = np.mean((1 - allocation) ** 2, axis=1)
            return np.r_[x.mean(), deficits]

        n = services * queues
        return Problem(FloatVar(np.zeros(n), np.ones(n), name="capacity"), objectives=objectives)

    return build
