#!/usr/bin/env python
# Created by "Thieu" at 16:49, 15/12/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Associate each three-objective vector with the nearest simplex reference line.

Run from the repository root after installing MetaMoo with
    python examples/utils/exam_ref_point.py
"""

import numpy as np

from metamoo.utils.ref_point import associate_with_reference_points, generate_reference_points

if __name__ == "__main__":
    # Six divisions of the three-objective simplex give 28 reference points.
    ref_points = generate_reference_points(3, 6)
    print(ref_points)
    print(ref_points.shape)

    pop_objs = np.array(
        [
            [1, 2, 3],
            [2, 1.5, 4],
            [2.5, 1, 3.5],
            [3, 3, 5],
            [3.5, 2.5, 2],
            [2, 3, 4],
            [4, 3, 5],
            [1.5, 2.4, 3.4],
        ]
    )

    # c1 holds zero-based reference indices and d1 holds perpendicular distances.
    c1, d1 = associate_with_reference_points(pop_objs, ref_points)
    print(c1)
    print(d1)
