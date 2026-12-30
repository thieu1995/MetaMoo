# Algorithm variants

Several optimizers use the same variation operators and differ in how they select survivors. The choice matters when many candidates share the same objective values, when the population grows during a run or when objectives outnumber the available slots.

## Use strength-based selection

```python
from metamoo import FloatVar, Problem, SPEA2Plus

# Intensity settings affect power use and light received by the dimmest desk.
task = Problem(
    FloatVar([0, 0, 0], [1, 1, 1]),
    objectives=lambda x: (x.sum(), x.min()),
    directions=("min", "max"),
)
solver = SPEA2Plus(epoch=20, pop_size=30, seed=42)
solver.solve(task)
for plan in sorted(solver.best_front, key=lambda a: a.objectives[0])[:3]:
    print(plan.solution, plan.objectives)
```

## Selection rules and parameters

| Class | Selection and source |
| --- | --- |
| `SPEA2Plus` | [SPEA2+ (2026 preprint)](https://arxiv.org/abs/2606.12382) removes dominated candidates by worst raw strength fitness, then by their sorted distances within the remaining dominated set. It retains SPEA2 tournaments and non-dominated truncation. |
| `BalancedNSGA2` | [Balanced NSGA-II (AAAI 2025)](https://arxiv.org/abs/2412.11931) splits a crowding tie at the cutoff by exact objective vector, allocates equal quotas, then samples residual slots without replacement. |
| `TruthfulNSGA2` | [Truthful NSGA-II (2024)](https://arxiv.org/abs/2407.17687) uses normalized Manhattan distance to earlier individuals in each stable objective ordering. Equal vectors have correlated tie order. |
| `NSDE` | [NSDE](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/nsde.py) combines DE/rand/1/bin with rank and crowding survival. Set `scale` (default 0.5), `cr` (0.7) and use at least four individuals. |
| `GDE3` | [GDE3](methods/gde3.md) compares each trial with its target and retains both for global truncation if neither dominates. The default crossover rate is 0.5. |
| `NSDER` | [NSDE-R](https://doi.org/10.1007/s00158-019-02272-0) replaces NSDE crowding with NSGA-III reference-direction survival. Set `n_divisions` as for NSGA3. |
| `AGEMOEA2` | [AGE-MOEA-II (GECCO 2022)](https://doi.org/10.1145/3512290.3528732) estimates the front exponent with Newton iterations, projects onto the fitted surface and uses two-segment geodesic distances. Singular intercepts fall back to axis ranges. Dominated fronts use distance to the ideal. |
| `CurrentNSGA2` | [NSGA-II with current crowding distance (2022)](https://doi.org/10.1145/3512290.3528847) deletes one candidate with the smallest distance at a time, draws uniformly among tied minima and recomputes crowding after each deletion. |
| `DynamicNSGA2` | [Dynamic NSGA-II (IJCAI 2026)](https://ijcai.org/proceedings/2026/0698.pdf) starts with four agents and doubles up to `pop_size` after at least `tau` offspring evaluations per phase (default 100). Uses current crowding and the cap described in Section 5. |

DynamicNSGA2 adapts the population schedule to MetaMoo's variation pipeline. Its evaluation count depends on the phase schedule. Read `model.nfe_counter` to see how many candidate designs were evaluated.
