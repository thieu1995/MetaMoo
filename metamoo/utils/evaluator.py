#!/usr/bin/env python
# Created by "Thieu" at 16:14, 11/03/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np


def gamma_metric(solutions, pareto_front):
    """ Compute the Gamma (ϒ) metric for convergence """
    total_distance = 0
    for sol in solutions:
        distances = np.linalg.norm(pareto_front - sol, axis=1)
        total_distance += np.min(distances)
    return total_distance / len(solutions)


def delta_metric(solutions, pareto_front):
    """ Compute the Delta (Δ) metric for diversity """

    solutions = np.array(solutions)  # Convert list of tuples to NumPy array
    sorted_solutions = solutions[solutions[:, 0].argsort()]  # Sort by first objective

    distances = [np.linalg.norm(sorted_solutions[i] - sorted_solutions[i + 1])
                 for i in range(len(sorted_solutions) - 1)]
    mean_dist = np.mean(distances)
    return np.sum(np.abs(distances - mean_dist)) / (len(solutions) * mean_dist)


def generate_true_pareto_front(obj_function, num_points=100):
    """ Generate the true Pareto front for a given ZDT function """
    f1_values = np.linspace(0, 1, num_points)  # Sample f1 values from 0 to 1

    if obj_function.__name__ == "zdt1":
        f2_values = 1 - np.sqrt(f1_values)
    elif obj_function.__name__ == "zdt2":
        f2_values = 1 - (f1_values ** 2)
    else:
        raise ValueError("Unknown objective function. True Pareto front equation missing.")

    pareto_front = np.column_stack((f1_values, f2_values))
    return pareto_front


# def hypervolume_metric(solutions, ref_point):
#     """ Compute Hypervolume (HV) metric """
#     hv = pg.hypervolume(solutions)
#     return hv.compute(ref_point)





# import numpy as np
#
# # Objective functions (example: minimize f1, f2, and f3)
# def objective_functions(x):
#     f1 = np.sum(x**2)
#     f2 = np.sum((x - 2)**2)
#     f3 = np.sum((x - 1)**4)
#     return np.array([f1, f2, f3])
#
# # Non-dominated sorting
# def non_dominated_sorting(pop_objs):
#     num_individuals = pop_objs.shape[0]
#     domination_count = np.zeros(num_individuals)
#     dominated_solutions = [[] for _ in range(num_individuals)]
#     fronts = [[]]
#
#     for p in range(num_individuals):
#         for q in range(num_individuals):
#             if all(pop_objs[p] <= pop_objs[q]) and any(pop_objs[p] < pop_objs[q]):
#                 dominated_solutions[p].append(q)
#             elif all(pop_objs[q] <= pop_objs[p]) and any(pop_objs[q] < pop_objs[p]):
#                 domination_count[p] += 1
#         if domination_count[p] == 0:
#             fronts[0].append(p)
#
#     i = 0
#     while len(fronts[i]) > 0:
#         next_front = []
#         for p in fronts[i]:
#             for q in dominated_solutions[p]:
#                 domination_count[q] -= 1
#                 if domination_count[q] == 0:
#                     next_front.append(q)
#         i += 1
#         fronts.append(next_front)
#
#     fronts.pop()
#     return fronts
#
# # Reference point generation
# def generate_reference_points(num_objectives, divisions):
#     if num_objectives == 1:
#         return np.linspace(0, 1, divisions).reshape(-1, 1)
#     else:
#         ref_points = []
#         for i in range(divisions + 1):
#             sub_points = generate_reference_points(num_objectives - 1, divisions - i)
#             for sub_point in sub_points:
#                 ref_points.append([i / divisions] + list(sub_point))
#         return np.array(ref_points)
#
# # Association with reference points
# def associate_with_reference_points(pop_objs, ref_points):
#     normalized_objs = pop_objs / np.linalg.norm(pop_objs, axis=1, keepdims=True)
#     distances = np.linalg.norm(
#         normalized_objs[:, np.newaxis, :] - ref_points[np.newaxis, :, :], axis=2
#     )
#     closest_points = np.argmin(distances, axis=1)
#     return closest_points, distances[np.arange(len(distances)), closest_points]
#
# # NSGA-III implementation
# def nsga_iii(objective_functions, num_individuals=100, num_generations=100, bounds=[-5, 5], num_objectives=3, divisions=10):
#     # Generate reference points
#     ref_points = generate_reference_points(num_objectives, divisions)
#
#     # Initialize population
#     population = np.random.uniform(bounds[0], bounds[1], size=(num_individuals, 5))
#
#     for generation in range(num_generations):
#         # Evaluate objective functions
#         pop_objs = np.array([objective_functions(ind) for ind in population])
#
#         # Non-dominated sorting
#         fronts = non_dominated_sorting(pop_objs)
#
#         # Selection based on reference points
#         new_population = []
#         for front in fronts:
#             if len(new_population) + len(front) <= num_individuals:
#                 new_population.extend(front)
#             else:
#                 closest_points, distances = associate_with_reference_points(pop_objs[front], ref_points)
#                 point_counts = np.bincount(closest_points, minlength=len(ref_points))
#                 for ref_point_idx in np.argsort(point_counts):
#                     ref_point_indices = np.where(closest_points == ref_point_idx)[0]
#                     if len(ref_point_indices) > 0:
#                         selected_idx = front[ref_point_indices[np.argmin(distances[ref_point_indices])]]
#                         new_population.append(selected_idx)
#                         if len(new_population) >= num_individuals:
#                             break
#                 break
#
#         # Update population
#         selected_population = population[new_population]
#
#         # Ensure enough individuals for crossover
#         if len(selected_population) < 2:
#             print("Population size too small for crossover. Stopping early.")
#             break
#
#         # Crossover and mutation
#         offspring = []
#         for _ in range(num_individuals // 2):
#             parents = selected_population[np.random.choice(len(selected_population), 2, replace=False)]
#             crossover_point = np.random.randint(1, len(parents[0]))
#             child1 = np.concatenate([parents[0][:crossover_point], parents[1][crossover_point:]])
#             child2 = np.concatenate([parents[1][:crossover_point], parents[0][crossover_point:]])
#
#             # Mutation
#             for child in [child1, child2]:
#                 if np.random.rand() < 0.1:
#                     child[np.random.randint(len(child))] += np.random.normal()
#                 offspring.append(child)
#
#         # Update population
#         population = np.array(offspring)
#
#         # Log progress
#         print(f"Generation {generation + 1}: Best front has {len(fronts[0])} solutions.")
#
#     # Final Pareto front
#     final_objs = np.array([objective_functions(ind) for ind in population])
#     final_fronts = non_dominated_sorting(final_objs)
#     return population[final_fronts[0]], final_objs[final_fronts[0]]
#
# # Run NSGA-III
# pareto_solutions, pareto_front = nsga_iii(objective_functions)
# print("Pareto solutions:", pareto_solutions)
# print("Pareto front:", pareto_front)
