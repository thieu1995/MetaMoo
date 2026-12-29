"""Pass --gui to select leaders interactively with Tk."""

import argparse

from metamoo import IMOPSO
from metamoo.core.benchmark import get_zdt2_problem


def main(gui=False):
    selector = None if gui else lambda archive: archive[:2]
    model = IMOPSO(epoch=3, pop_size=20, seed=10, leader_selector=selector)
    model.solve(get_zdt2_problem())
    model.plot_pareto_front(show_plot=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true")
    main(parser.parse_args().gui)
