# Choosing an optimizer

Start with the decisions you control, the number of objectives and the constraints. If your variables are continuous, you have two or three objectives and every evaluation is inexpensive, [NSGA-II](methods/nsga2.md) is a practical starting point. It ranks candidates by nondominance and favors less crowded regions when the last accepted front has more candidates than available slots.

## Algorithm families

| Search mechanism | When it is useful | Examples |
| --- | --- | --- |
| Dominance-based selection | Maintain trade-offs by combining dominance and local density | [NSGA2](methods/nsga2.md), [SPEA2](methods/spea2.md) |
| Differential evolution | Generate continuous trial designs from differences between existing candidates | [GDE3](methods/gde3.md), [NSDE and NSDE-R](variants.md) |
| Reference directions | Keep alternatives spread across several objectives | [NSGA3](methods/nsga3.md), [RVEA](methods/rvea.md), [ThetaDEA](methods/theta_dea.md) |
| Decomposition | Assign a scalar subproblem to each weight vector and exchange information locally | [MOEAD](methods/moead.md), [MOEADDRA](methods/moead_dra.md) |
| Indicators | Select solutions by their contribution to an approximation set | [IBEA](methods/ibea.md), [HypE](methods/hype.md), [SMSEMOA](methods/smsemoa.md) |
| Swarms | Move particles using leaders in an external archive | [GridMOPSO](methods/gridmopso.md), [SMPSO](methods/smpso.md) |
| Local improvement | Explore neighboring decisions or use gradient information | [NSLS](methods/nsls.md), [MTS](methods/mts.md), [MOSD](methods/mosd.md) |

## Special requirements

| What changes in your problem? | Where to begin |
| --- | --- |
| Several inequalities make feasible designs rare | [CCMO](methods/ccmo.md) explores feasible and unconstrained solutions together. [PPS](methods/pps.md) changes how constraints influence the search over time. |
| A simulation is expensive | [ParEGO](methods/parego.md) proposes individual observations. [KRVEA](methods/krvea.md) can evaluate a batch. For expensive constraints consider [MGSAEA](methods/mgsaea.md). |
| Most variables should stay at zero | [SparseEA](methods/sparseea.md) evolves a separate activity mask. [SGECF](methods/sgecf.md) uses the active counts of elite solutions. |
| Different designs have similar outcomes | [CoMMEA](methods/commea.md) and [HREA](methods/hrea.md) preserve alternatives in decision space. |
| A decision maker can express preferences | [RNSGA2](methods/rnsga2.md) accepts aspiration points. [KnEA](methods/knea.md) identifies knees. [IMOPSO](https://github.com/thieu1995/MetaMoo/blob/main/examples/exam_imopso.py) accepts a leader-selection callback. |
| The search covers related tasks | [MOMFEAII](methods/momfeaii.md) learns when to share decisions. [NBLEA](methods/nblea.md) models a leader and follower. |
| Grouping variables could simplify a large problem | [WOF](methods/wof.md) optimizes group weights. [GLMO](methods/glmo.md) applies linked mutation to a group. |

## Many objectives

In the following service allocation problem, each queue would benefit from a larger reservation. That increases the total cost. The five-objective search keeps a separate deficit for each of the four queues.

```python
import numpy as np
from metamoo import FloatVar, NSGA3, ParallelCoordinatePlot, Problem

# Four services compete for capacity. Minimize average cost and four deficits.
problem = Problem(
    FloatVar([0] * 4, [1] * 4, name="capacity"),
    objectives=lambda x: np.r_[x.mean(), (1 - x)**2],
)
model = NSGA3(epoch=30, pop_size=35, n_divisions=3, seed=7)
model.solve(problem)

# The costs are all in [0, 1]. Shortlist plans with a small worst cost.
plans = sorted(model.best_front, key=lambda a: max(a.objectives))
print("Capacities", plans[0].solution)
print("Cost and deficits", plans[0].objectives)
ParallelCoordinatePlot(save_file_path="services.png", show_plot=False).plot(
    plans[:8], objectives=None
)
```

For M objectives and H divisions, NSGA3 constructs binomial(M + H − 1, H) directions. When omitted, H is at most 10 and reduced until the lattice fits max(100, population size) or H reaches one. Pass `ref_dirs` to NSGA3 or NSDER to supply a matrix with one direction per row. MOEAD uses exactly one weight vector per population member. Set `n_neighbors` between two and the population size. The implementations use dense pairwise matrices and are intended for moderate populations.

## Similar names in the NSGA-II family

| Class | What changes | Where to start |
| --- | --- | --- |
| `NSGA2` | A fixed population evolves under fixed objectives and constraints. | [Constrained design](methods/nsga2.md) |
| `DynamicNSGA2` | The population starts at four and grows after each phase of at least `tau` offspring evaluations. | [Population growth](variants.md) |
| `DNSGA2` | Objective or constraint values can change during a run. The solver introduces new or mutated designs after detection. | [Tracking a moving target](methods/dnsga2.md) |
| `DNNSGA2` | Nearby decisions compete. Distinct designs can lead to the same trade-off. | [Sensor placement](methods/dnnsga2.md) |

For a changing environment, define `advance(problem, epoch)`. Set the starting conditions at epoch zero so repeated calls to `solve` replay the same sequence. Both `DNSGA2` and [SGEA](methods/sgea.md) sample the current population at epoch boundaries. A change that affects only unsampled designs can go undetected. Use `probe=1` to check all individuals. Inspect `changes` and `snapshots` to see when an update was detected and which designs preceded it. Inspect the latest environmental state before choosing a solution.

## Algorithm conventions and references

NSGA1 samples parents uniformly and uses elitist rank survival. NSGA2 uses binary rank and crowding tournaments. NSGA3 uses random mating on box problems and violation tournaments on constrained problems, followed by reference-direction survival. MOPSO samples archive members uniformly. [GridMOPSO](methods/gridmopso.md) weights cells by inverse occupancy and [SMPSO](methods/smpso.md) runs crowding tournaments. Treat these as implementation choices when reproducing papers.

- [Zitzler, Laumanns and Thiele, SPEA2 (2001)](https://www.research-collection.ethz.ch/entities/publication/f42ec779-578b-4233-82d6-4034fa9a44f4)
- [Zhang and Li, MOEA/D (2007)](https://doi.org/10.1109/TEVC.2007.892759)

See the [full catalogue](methods/index.md) for parameters, example scripts and implementation notes.
