"""Pass --gui to select leaders interactively with Tk.

Run from the repository root after installing MetaMoo with
    python examples/exam_imopso.py
"""

import argparse

from metamoo import IMOPSO, FloatVar, Problem


def main(gui=False):
    # Each slider is a training intensity. Balance effort against skills left to learn.
    task = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x.mean(), ((1 - x) ** 2).mean()))

    def prefer_moderate_effort(archive):
        # Steer the swarm towards plans close to a 40% average intensity.
        return sorted(archive, key=lambda a: abs(a.objectives[0] - 0.4))[:2]

    # Pass --gui to choose leaders yourself at each step.
    selector = None if gui else prefer_moderate_effort
    model = IMOPSO(epoch=3, pop_size=20, seed=10, leader_selector=selector)
    model.solve(task)
    model.plot_pareto_front(show_plot=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true")
    main(parser.parse_args().gui)
