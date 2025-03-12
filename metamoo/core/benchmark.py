#!/usr/bin/env python
# Created by "Thieu" at 16:17, 11/03/2025 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from metamoo.core.problem import Problem, FloatVar


### Test with a simple problem
def get_simple_problem():
    def objectives(x):
        f1 = np.sum(x ** 2)
        f2 = np.sum((x - 1) ** 2 - np.abs(x))
        f3 = np.sum(np.sin(x) + x**2 - 5*x)
        return f1, f2, f3

    problem = Problem(
        objectives=objectives,
        bounds=FloatVar(lb=(-1.,) * 15, ub=(1.,) * 15)
    )
    return problem


### Test with a more complex problem
def get_complex_problem():
    from enoppy.paper_based.moeosma_2023 import SpeedReducerProblem

    srp_prob = SpeedReducerProblem()
    problem = Problem(
        objectives=srp_prob.get_objs,
        bounds=FloatVar(srp_prob.lb, srp_prob.ub)
    )
    return problem


### Test with Zitzler's test functions
def get_zdt1_problem():
    def objectives(x):
        """ ZDT1 multi-objective function """
        f1 = x[0]
        g = 1 + 9 * np.sum(x[1:]) / (len(x) - 1)
        f2 = g * (1 - np.sqrt(x[0] / g))
        return f1, f2

    def tpf(n_points=100):
        f1_values = np.linspace(0, 1, n_points)  # Sample f1 values from 0 to 1
        f2_values = 1 - np.sqrt(f1_values)
        pf = np.column_stack((f1_values, f2_values))
        return pf

    problem = Problem(
        objectives=objectives,
        bounds=FloatVar(lb=(0.,) * 30, ub=(1.,) * 30),
        tpf=tpf(n_points=100)
    )
    return problem


### Test with Zitzler's test functions
def get_zdt2_problem():
    def objectives(x):
        """ ZDT2 multi-objective function (non-convex Pareto front) """
        f1 = x[0]
        g = 1 + 9 * np.sum(x[1:]) / (len(x) - 1)
        f2 = g * (1 - (f1 / g) ** 2)
        return f1, f2

    def tpf(n_points=100):
        f1_values = np.linspace(0, 1, n_points)  # Sample f1 values from 0 to 1
        f2_values = 1 - (f1_values ** 2)
        pf = np.column_stack((f1_values, f2_values))
        return pf

    problem = Problem(
        objectives=objectives,
        bounds=FloatVar(lb=(0.,) * 30, ub=(1.,) * 30),
        tpf=tpf(n_points=100)
    )
    return problem
