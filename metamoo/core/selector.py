#!/usr/bin/env python
# Created by "Thieu" at 8:57 AM, 16/10/2024 --------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from metamoo.core.prototype import Agent
from metamoo.utils.distance import calculate_crowding_distance
from metamoo.utils.ref_point import associate_with_reference_points, normalized_intercepts


class Selector(ABC):
    @abstractmethod
    def do(self, agents: List[Agent], fronts=None, n_parents=None) -> List[Agent]:
        pass


class BinarySelector(Selector):
    def __init__(self, seed=None):
        self.seed = seed
        self.generator = np.random.default_rng(seed)

    def do(self, agents: List[Agent], fronts=None, n_parents=None):
        selected_idx = self.generator.choice(len(agents), n_parents, replace=False)
        return [agents[idx] for idx in selected_idx]


class TournamentSelector(Selector):
    def __init__(self, k=2, seed=None):
        self.k = k
        self.seed = seed
        self.generator = np.random.default_rng(seed)

    def do(self, agents: List[Agent], fronts=None, n_parents=None):
        ranks = {}
        for rank, front in enumerate(fronts):
            crowding = calculate_crowding_distance([agents[i] for i in front])
            ranks.update({i: (rank, -d) for i, d in zip(front, crowding)})
        selected_parents = []
        while len(selected_parents) < n_parents:
            selected = self.generator.choice(len(agents), self.k, replace=False)
            selected_parents.append(min(selected, key=ranks.get))
        return [agents[idx] for idx in selected_parents]


class NsgaSelector(Selector):
    def __init__(self, seed=None):
        self.seed = seed
        self.generator = np.random.default_rng(seed)

    def do(self, agents: List[Agent], fronts=None, n_parents=None):
        pop_selected = []
        for front in fronts:
            if len(pop_selected) + len(front) <= n_parents:
                pop_selected.extend(front)
            else:
                # Nếu thêm cả front sẽ vượt quá pop_size, chọn ngẫu nhiên từ front cuối cùng
                remaining_slots = n_parents - len(pop_selected)
                pop_selected.extend(self.generator.choice(front, remaining_slots, replace=False))
                break
        return [agents[idx] for idx in pop_selected]


class Nsga2Selector(Selector):
    def __init__(self, seed=None):
        self.seed = seed
        self.generator = np.random.default_rng(seed)

    def do(self, agents: List[Agent], fronts=None, n_parents=None):
        pop_selected = []
        for front in fronts:
            if len(pop_selected) + len(front) <= n_parents:
                pop_selected.extend(front)
            else:
                remaining = n_parents - len(pop_selected)
                if remaining:
                    chosen = self.truncate([agents[i] for i in front], remaining)
                    pop_selected.extend(front[i] for i in chosen)
                break
        return [agents[idx] for idx in pop_selected]

    def truncate(self, front, size):
        """Return local survivor indices for the splitting front."""
        dist = calculate_crowding_distance(front)
        return np.argsort(-dist, kind="stable")[:size]


class Nsga3Selector(Selector):
    def __init__(self, seed=None):
        self.seed = seed
        self.generator = np.random.default_rng(seed)

    def do(self, agents: List[Agent], fronts=None, n_parents=None, ref_points=None, ideal=None):
        selected = []
        for front in fronts:
            if len(selected) == n_parents:
                break
            if len(selected) + len(front) <= n_parents:
                selected.extend(front)
                continue
            values = np.array([agents[i].costs for i in selected + list(front)], dtype=float)
            normalized = normalized_intercepts(values, ideal)
            refs, distances = associate_with_reference_points(normalized, ref_points)
            counts = np.bincount(refs[: len(selected)], minlength=len(ref_points))
            niches = {}
            for j, i in enumerate(front, start=len(selected)):
                niches.setdefault(refs[j], []).append((distances[j], i))
            while len(selected) < n_parents:
                available = np.array(list(niches))
                least = available[counts[available] == counts[available].min()]
                # Every least-loaded niche is selected once before it can be revisited.
                for r in self.generator.permutation(least)[: n_parents - len(selected)]:
                    candidates = niches[r]
                    pos = (
                        min(range(len(candidates)), key=candidates.__getitem__)
                        if counts[r] == 0
                        else self.generator.integers(len(candidates))
                    )
                    selected.append(candidates.pop(pos)[1])
                    counts[r] += 1
                    if not candidates:
                        del niches[r]
            break
        return [agents[i] for i in selected]
