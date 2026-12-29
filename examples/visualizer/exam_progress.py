"""Compare early and late solutions with the analytical ZDT1 front."""

from metamoo import NSGA2, FrontEvolutionPlot, UniformFlipMutator
from metamoo.core.benchmark import get_zdt1_problem


def main():
    problem = get_zdt1_problem()
    mutation = UniformFlipMutator(kind="multi", mutation_rate=1 / 30, lb=problem.lb, ub=problem.ub)
    model = NSGA2(epoch=100, pop_size=80, seed=42, mutator=mutation, save_history=True)
    model.solve(problem)
    FrontEvolutionPlot(show_plot=True).plot(model.history, problem.tpf)
    model.plot_pareto_front(show_plot=True)
    model.plot_convergence(show_plot=True)


if __name__ == "__main__":
    main()
