#!/usr/bin/env python
# Created by "Thieu" at 01:26, 15/12/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Compare crowding distances calculated from an objective matrix and a list of agents.

Run from the repository root after installing MetaMoo with
    python examples/utils/exam_distance.py
"""

import numpy as np

from metamoo.core.prototype import Agent
from metamoo.utils.distance import calculate_crowding_distance

if __name__ == "__main__":
    # One nondominated front of five designs. Large gaps favor isolated points.
    objectives = np.array([[0, 1], [0.1, 0.9], [0.2, 0.8], [0.6, 0.4], [1, 0]])
    distance = calculate_crowding_distance(objectives)
    print("Crowding distances", distance)

    # You can pass model.best_front directly. Boundary points get infinite distance.
    agents = [Agent(objectives=row) for row in objectives]
    np.testing.assert_allclose(calculate_crowding_distance(agents), distance)
    print("Boundary points", objectives[np.isinf(distance)])
